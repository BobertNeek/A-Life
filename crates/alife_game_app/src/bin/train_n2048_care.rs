//! Offline care training command.

use alife_game_app as app;
use alife_game_app::FoundationTeacherLesson as Lesson;
use std::{
    collections::BTreeMap,
    ffi::OsString,
    io::Read,
    path::{Path, PathBuf},
    str::FromStr,
};

type DynError = Box<dyn std::error::Error>;
type Res<T = ()> = Result<T, DynError>;

const STACK: usize = 32 * 1024 * 1024;
const USAGE_MISSING: &str = "usage: train_n2048_care --pilot|--teacher-pilot|--cycle OUTPUT_DIRECTORY [TICKS] [--seed N] [--food-after-world-tick N] | --resume-cycle PREVIOUS_DIRECTORY OUTPUT_DIRECTORY [TICKS] [--seed N] | --refresh-terrain-founder SOURCE_DIRECTORY OUTPUT_DIRECTORY\nFresh --cycle only: [--sensor-profile grounded-terrain-vision-v1|grounded-terrain-motion-v3]";
const USAGE_UNKNOWN: &str = USAGE_MISSING;

struct Args(std::iter::Peekable<std::iter::Skip<std::env::ArgsOs>>);

impl Args {
    fn new() -> Self {
        Self(std::env::args_os().skip(1).peekable())
    }
    fn req(&mut self, msg: &str) -> Res<OsString> {
        self.0.next().ok_or_else(|| msg.into())
    }
    fn path(&mut self, msg: &str) -> Res<PathBuf> {
        Ok(PathBuf::from(self.req(msg)?))
    }
    fn parse<T: FromStr>(&mut self, msg: &str) -> Res<T>
    where
        T::Err: Into<DynError>,
    {
        self.req(msg)?.to_string_lossy().parse().map_err(Into::into)
    }
    fn lesson(&mut self, msg: &str) -> Res<Lesson> {
        Ok(parse_lesson(&self.req(msg)?.to_string_lossy())?)
    }
    fn opt<T: FromStr>(&mut self, slot: &mut Option<T>, label: &str) -> Res
    where
        T::Err: Into<DynError>,
    {
        self.opt2(slot, &format!("duplicate {label}"), &format!("missing {label}"))
    }
    fn opt2<T: FromStr>(&mut self, slot: &mut Option<T>, dup: &str, miss: &str) -> Res
    where
        T::Err: Into<DynError>,
    {
        reject(slot.is_some(), dup)?;
        *slot = Some(self.parse(miss)?);
        Ok(())
    }
    fn has_pos(&mut self) -> bool {
        self.0.peek().is_some_and(|v| !v.to_string_lossy().starts_with("--"))
    }
    fn finish(&mut self, msg: &str) -> Res {
        reject(self.0.next().is_some(), msg)
    }
}

fn reject(cond: bool, msg: &str) -> Res {
    if cond {
        Err(msg.into())
    } else {
        Ok(())
    }
}

fn flag(slot: &mut bool, dup: &str) -> Res {
    reject(*slot, dup)?;
    *slot = true;
    Ok(())
}

fn show_pretty(v: &impl serde::Serialize) -> Res {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}

fn worker<T: Send + 'static, E: std::fmt::Display>(
    name: &str,
    panic: &str,
    f: impl FnOnce() -> Result<T, E> + Send + 'static,
) -> Res<T> {
    Ok(std::thread::Builder::new()
        .name(name.into())
        .stack_size(STACK)
        .spawn(move || f().map_err(|e| e.to_string()))?
        .join()
        .map_err(|_| panic)??)
}

fn read_bounded_json<T: serde::de::DeserializeOwned>(path: &Path, reparse: bool, err: &str) -> Res<T> {
    let meta = std::fs::symlink_metadata(path)?;
    let bad = !meta.is_file() || (reparse && meta.file_type().is_symlink()) || meta.len() > 1024 * 1024;
    reject(bad, err)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        reject(reparse && meta.file_attributes() & 0x400 != 0, "continuous request reparse points are refused")?;
    }
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn read_opt_json<T: serde::de::DeserializeOwned>(path: &Path) -> Res<Option<T>> {
    path.exists()
        .then(|| std::fs::read(path))
        .transpose()?
        .map(|b| serde_json::from_slice(&b))
        .transpose()
        .map_err(Into::into)
}

fn main() -> Res {
    let mut args = Args::new();
    let mode = args.req(USAGE_MISSING)?;
    match mode.to_string_lossy().as_ref() {
        "--build-info" => {
            args.finish("unexpected build-info argument")?;
            let info = serde_json::json!({
                "schema": 1, "kind": "native-training-build-info-v1",
                "package": env!("CARGO_PKG_NAME"), "version": env!("CARGO_PKG_VERSION"),
                "cargo_reported_profile": env!("ALIFE_GAME_APP_CARGO_PROFILE"),
                "cargo_reported_opt_level": env!("ALIFE_GAME_APP_CARGO_OPT_LEVEL"),
                "cargo_reported_target": env!("ALIFE_GAME_APP_CARGO_TARGET"),
                "debug_assertions": cfg!(debug_assertions),
                "selected_package_feature_flags": {
                    "foundation-training": cfg!(feature = "foundation-training"), "cpu-training": cfg!(feature = "cpu-training"),
                    "gpu-runtime": cfg!(feature = "gpu-runtime"), "gpu-tests": cfg!(feature = "gpu-tests"), "bevy-app": cfg!(feature = "bevy-app"),
                },
            });
            println!("{info}");
        }
        "--resident-contract" => {
            args.finish("unexpected resident-contract argument")?;
            let contract = serde_json::json!({"schema":1,"kind":"native-resident-serial-v1",
                "producer_arguments":"--resident-serial STORE REQUEST_JSON",
                "recovery_arguments":"--recover-resident STORE",
                "actor_Adam_resident":true,"critic_RAM_continuity":true,"fresh_private_cohorts":true,
                "provisional_until_snapshot":true,"canonical_publication_by_owner":true,
                "finite_continuous_feeding":true,"max_continuous_feeding_decisions":36000,
                "causal_collection_metrics_schema":1,"mid_world_offline_policy_install":true,
                "same_individual_ppo":true,"restore_current_private_world":true,
                "continuous_care_assistance":true,"continuous_sparse_safe_food_imitation":true,
                "full_sampling_state_checkpoint":true,"in_world_cutoff":true,
                "same_individual_arguments":"--resident-continuous STORE REQUEST_JSON",
                "max_total_trained_decisions":10_000_000,"max_decisions_per_update":36_000,
                "world_ticks_per_second":alife_world::WORLD_TICKS_PER_SECOND,
                "temporary_budget_enforced_during_writes":true,
                "recoverable_predispatch_initialization":true,
                "temporary_budget_scope":"STORE/.run logical file bytes including staging and native validation scratch",
                "cleanup_arguments":"--finish-resident-run STORE","bound_run_cleanup":true});
            println!("{contract}");
        }
        "--recover-resident" => {
            let store = args.path("missing resident store")?;
            args.finish("unexpected resident recovery argument")?;
            println!("{}", app::recover_resident_serial_checkpoint(&store)?);
        }
        "--finish-resident-run" => {
            let store = args.path("missing resident store")?;
            args.finish("unexpected resident cleanup argument")?;
            println!("{}", app::finish_resident_serial_run(&store)?);
        }
        "--resident-serial" => {
            let store = args.path("missing resident store")?;
            let req_path = args.path("missing resident request JSON")?;
            args.finish("unexpected resident serial argument")?;
            let req: app::ResidentSerialRequest =
                read_bounded_json(&req_path, false, "resident request must be a bounded regular JSON file")?;
            let out = worker("resident-serial-care", "resident serial worker panicked", move || {
                app::run_resident_serial_care(&store, req)
            })?;
            println!("{out}");
        }
        "--resident-continuous" => {
            let store = args.path("missing continuous store")?;
            let req_path = args.path("missing continuous request JSON")?;
            args.finish("unexpected continuous resident argument")?;
            let req: app::ResidentContinuousRequest =
                read_bounded_json(&req_path, true, "continuous request must be a bounded regular JSON file")?;
            let out = worker("resident-continuous-care", "continuous resident worker panicked", move || {
                app::run_resident_continuous_care(&store, req)
            })?;
            println!("{out}");
        }
        "--final-private-life-contract" => {
            args.finish("unexpected final-private-life-contract argument")?;
            let contract = serde_json::json!({
                "schema":1,"kind":"native-final-private-life-capture-v1",
                "argument":"--preserve-final-private-life",
                "default_directory_capture":false,"default_current_file_capture":true,
                "exact_runtime_capture":true,"durable_publish_and_rebind":true,
            });
            println!("{contract}");
        }
        "--prior-context-contract" => {
            args.finish("unexpected prior-context-contract argument")?;
            println!("{}", app::GpuLiveBrainRuntime::semantic_prior_context_contract());
        }
        "--refresh-terrain-founder" => {
            let src = args.path("missing terrain source")?;
            let out = args.path("missing founder revision output")?;
            args.finish("unexpected founder revision argument")?;
            show_pretty(&app::refresh_terrain_founder(&src, &out)?)?;
        }
        "--teacher-adapted" => {
            let src = args.path("missing adaptation source")?;
            let out = args.path("missing teacher output")?;
            let ticks = args.parse("missing ticks")?;
            let seed = args.parse("missing seed")?;
            let lesson = args.lesson("missing lesson")?;
            args.finish("unexpected adapted teacher argument")?;
            let r = app::run_adapted_foundation_teacher_pilot(&src, &out, seed, ticks, lesson)?;
            show_pretty(&r)?;
        }
        "--continue-terrain" => {
            let src = args.path("missing source cohort")?;
            let out = args.path("missing continuation output")?;
            let (mut preserve_from, mut legacy, mut template) = (None, None, None);
            while let Some(f) = args.0.next() {
                let val = args.req("missing continuation flag value")?;
                match f.to_string_lossy().as_ref() {
                    "--preserve-objective-state-from" => preserve_from = Some(val.to_string_lossy().parse::<u16>()?),
                    "--legacy-source-phenotype" => legacy = Some(PathBuf::from(val)),
                    "--terrain-template" => template = Some(PathBuf::from(val)),
                    _ => return Err("unexpected continuation flag".into()),
                }
            }
            let r = app::continue_foundation_to_terrain_with_legacy(
                &src,
                &out,
                preserve_from,
                legacy.as_deref(),
                template.as_deref(),
            )?;
            show_pretty(&r)?;
        }
        "--adapt-terrain" => {
            let src = args.path("missing source cohort")?;
            let out = args.path("missing adaptation output")?;
            args.finish("unexpected adaptation argument")?;
            show_pretty(&app::adapt_foundation_to_terrain(&src, &out)?)?;
        }
        "--inspect-cycle" => {
            let dir = args.path("missing cycle directory")?;
            args.finish("unexpected inspect-cycle argument")?;
            return inspect_cycle(&dir);
        }
        "--warmup" => {
            let out = args.path("missing warm-up output")?;
            let manifest = args.path("missing demonstration manifest")?;
            let epochs = args.0.next().map(|v| v.to_string_lossy().parse::<u32>()).transpose()?.unwrap_or(2);
            args.finish("unexpected warm-up argument")?;
            let r = worker("foundation-imitation-warmup", "warm-up thread panicked", move || {
                app::run_foundation_imitation_warmup(&out, &manifest, epochs)
            })?;
            show_pretty(&r)?;
        }
        "--evaluate" => return run_evaluate(&mut args),
        m @ ("--pilot" | "--teacher-pilot" | "--cycle" | "--resume-cycle") => return run_pilot_or_cycle(m, &mut args),
        _ => return Err(USAGE_UNKNOWN.into()),
    }
    Ok(())
}

fn run_evaluate(args: &mut Args) -> Res {
    let out = args.path("missing evaluation output")?;
    let asset_path = args.path("missing founder asset")?;
    let lesson = args.lesson("missing evaluation lesson")?;
    let ticks = args.parse("missing evaluation tick count")?;
    let seed = args.parse("missing evaluation world seed")?;
    let fseed = args.parse("missing evaluation founder seed")?;
    let mut eval = app::FoundationEvaluationConfig::default();
    let (mut request_token, mut silent, mut temp_set, mut need_set) = (None, false, false, false);
    // Preserve the legacy optional X/Z relocation, then accept explicit controls.
    if args.has_pos() {
        eval.food_position = Some([args.parse("missing evaluation food X")?, args.parse("missing evaluation food Z")?]);
    }
    while let Some(f) = args.0.next() {
        match f.to_string_lossy().as_ref() {
            "--evaluation-sampling-temperature" => {
                flag(&mut temp_set, "duplicate evaluation sampling temperature")?;
                eval.sampling_temperature = args.parse("missing evaluation sampling temperature")?;
            }
            "--food-need-condition" => {
                flag(&mut need_set, "duplicate food need condition")?;
                eval.food_need_condition = args.parse("missing food need condition")?;
            }
            "--request-token" => args.opt(&mut request_token, "request token")?,
            "--silent-request" => silent = true,
            _ => return Err("unexpected evaluation argument".into()),
        }
    }
    eval.validate()?;
    if silent && request_token.is_none() {
        let care = matches!(lesson, Lesson::EatHeldFood | Lesson::EatReachableFood | Lesson::Feeding);
        reject(!care, "silence requires a care lesson or controlled request token")?;
        eval.silent_request = true;
    }
    if request_token.is_some() {
        reject(
            lesson != Lesson::VocabularyReception || eval.food_position.is_some(),
            "request comparison applies to reception without food relocation",
        )?;
        reject(
            temp_set || need_set,
            "evaluation sampling/food need controls do not apply to controlled request comparisons",
        )?;
    }
    let asset = alife_core::FoundationWeightAsset::decode_canonical(&std::fs::read(asset_path)?)?;
    // Evaluation uses the same production debug runtime as training. Give
    // its bounded worker the same Windows stack rather than overflowing main.
    let receipt = worker("foundation-evaluation", "evaluation thread panicked", move || match request_token {
        Some(token) => app::run_foundation_request_evaluation(
            &out,
            seed,
            fseed,
            ticks,
            asset,
            app::FoundationEvaluationRequest { token, silent },
        ),
        None => app::run_foundation_evaluation_pilot_with_config(&out, seed, fseed, ticks, lesson, eval, asset),
    })?;
    show_pretty(&receipt)
}

#[derive(Default)]
struct CycleArgs {
    previous: Option<PathBuf>,
    fresh_sensor_profile: Option<alife_core::SensorProfile>,
    output: PathBuf,
    ticks: usize,
    seed: u64,
    food_after: Option<u64>,
    lesson: Option<Lesson>,
    food_need: Option<app::FoundationFoodNeedCondition>,
    objective_from: Option<u16>,
    temperature: Option<f32>,
    rehearsal_epochs: Option<u32>,
    archived_manifest: Option<PathBuf>,
    archived_epochs: Option<u32>,
    center_adv: bool,
    preserve_final: bool,
}

fn run_cycle_worker(c: CycleArgs) -> Res<app::FoundationCycleReceipt> {
    let prev = |msg: &'static str| c.previous.as_deref().ok_or(msg);
    let (o, s, t, temp) = (&c.output, c.seed, c.ticks, c.temperature.unwrap_or(1.0));
    if let Some(profile) = c.fresh_sensor_profile {
        app::run_fresh_foundation_training_cycle(o, s, t, profile, c.lesson, c.food_after)
    } else if c.preserve_final {
        let p = prev("final private-life capture needs an existing checkpoint")?;
        let l = c.lesson.ok_or("final private-life capture requires a lesson")?;
        let need = c.food_need.unwrap_or_default();
        app::resume_foundation_training_cycle_with_final_private_life(p, o, s, t, l, temp, need)
    } else if c.center_adv {
        let p = prev("actor centering needs existing checkpoint")?;
        app::resume_foundation_grab_cycle_with_centered_actor_advantages(p, o, s, t, temp)
    } else if let Some(m) = c.archived_manifest {
        let p = prev("archived replay needs existing checkpoint")?;
        let ep = c.archived_epochs.ok_or("archived replay needs an epoch budget")?;
        app::resume_foundation_grab_cycle_with_archived_success_replay(p, o, s, t, temp, &m, ep)
    } else if let Some(ep) = c.rehearsal_epochs {
        let p = prev("acquisition rehearsal needs existing checkpoint")?;
        app::resume_foundation_grab_cycle_with_acquisition_rehearsal(p, o, s, t, temp, ep)
    } else if let Some(cond) = c.food_need {
        let p = prev("food need condition requires an existing checkpoint")?;
        let l = c.lesson.ok_or("food need condition requires a lesson")?;
        app::resume_foundation_training_cycle_with_food_need(p, o, s, t, l, temp, cond)
    } else if let Some(temp) = c.temperature {
        let p = prev("sampling diagnostic needs existing checkpoint")?;
        let l = c.lesson.ok_or("sampling diagnostic needs lesson")?;
        app::resume_foundation_training_cycle_with_lesson_temperature(p, o, s, t, l, temp)
    } else if let Some(ver) = c.objective_from {
        let p = prev("objective transition needs a source cycle")?;
        app::resume_foundation_training_cycle_with_objective_transition(p, o, s, t, ver, c.lesson)
    } else {
        match (c.previous.as_deref(), c.food_after, c.lesson) {
            (p, None, Some(l)) => app::run_foundation_training_cycle_with_lesson(p, o, s, t, l),
            (_, Some(_), Some(_)) => Err("food delay and lesson cannot be combined".into()),
            (Some(p), Some(fa), None) => app::resume_foundation_training_cycle_with_food_delay(p, o, s, t, fa),
            (Some(p), None, None) => app::resume_foundation_training_cycle(p, o, s, t),
            (None, Some(fa), None) => app::run_foundation_training_cycle_with_food_delay(o, s, t, fa),
            (None, None, None) => app::run_foundation_training_cycle(o, s, t),
        }
    }
}

fn run_pilot_or_cycle(mode: &str, args: &mut Args) -> Res {
    let first = args.path("missing output directory")?;
    let (previous, output) = if mode == "--resume-cycle" {
        (Some(first), args.path("missing new output directory")?)
    } else {
        (None, first)
    };
    let ticks = args.has_pos().then(|| args.parse("missing ticks")).transpose()?.unwrap_or(32);
    let (mut fseed, mut fpos) = (None, None);
    let mut c = CycleArgs { previous, output, ticks, seed: 0x2026_0921, ..Default::default() };
    while let Some(f) = args.0.next() {
        match f.to_string_lossy().as_ref() {
            "--seed" => c.seed = args.parse("missing training seed")?,
            "--sensor-profile" => {
                reject(mode != "--cycle", "--sensor-profile is only for fresh --cycle training")?;
                reject(c.fresh_sensor_profile.is_some(), "duplicate sensor profile")?;
                let name = args.req("missing sensor profile")?;
                c.fresh_sensor_profile = Some(app::parse_fresh_care_sensor_profile(&name.to_string_lossy())?);
            }
            "--preserve-final-private-life" => {
                flag(&mut c.preserve_final, "duplicate final private-life capture flag")?
            }
            "--center-actor-advantages" => flag(&mut c.center_adv, "duplicate actor advantage centering flag")?,
            "--archived-success-manifest" => {
                reject(c.archived_manifest.is_some(), "duplicate archived success manifest")?;
                c.archived_manifest = Some(args.path("missing archived success manifest")?);
            }
            "--archived-success-epochs" => args.opt(&mut c.archived_epochs, "archived success epochs")?,
            "--acquisition-rehearsal-epochs" => args.opt(&mut c.rehearsal_epochs, "acquisition rehearsal epochs")?,
            "--sampling-temperature" => args.opt(&mut c.temperature, "sampling temperature")?,
            "--food-need-condition" => args.opt(&mut c.food_need, "food need condition")?,
            "--food-after-world-tick" => {
                args.opt2(&mut c.food_after, "duplicate food availability flag", "missing food availability tick")?
            }
            "--founder-seed-base" => {
                args.opt2(&mut fseed, "duplicate founder seed flag", "missing founder seed base")?
            }
            "--food-position" => {
                reject(fpos.is_some(), "duplicate food position flag")?;
                fpos = Some([args.parse("missing food x")?, args.parse("missing food y")?]);
            }
            "--preserve-objective-state-from" => args.opt2(
                &mut c.objective_from,
                "duplicate objective transition flag",
                "missing source objective version",
            )?,
            "--lesson" => {
                reject(c.lesson.is_some(), "duplicate lesson flag")?;
                c.lesson = Some(args.lesson("missing teacher lesson")?);
            }
            _ => return Err("unexpected argument".into()),
        }
    }
    let is_resume = mode == "--resume-cycle";
    let has_trans = c.objective_from.is_some() || c.food_after.is_some();
    let sealed_grab = is_resume && c.previous.is_some() && c.lesson == Some(Lesson::GrabFood) && !has_trans;
    let has_arch = c.archived_manifest.is_some() || c.archived_epochs.is_some();
    reject(
        c.food_need.is_some()
            && (!is_resume || !matches!(c.lesson, Some(Lesson::Feeding | Lesson::RelocatedFood)) || has_trans),
        "food need condition requires a Feeding/RelocatedFood --resume-cycle without objective or food-delay overrides",
    )?;
    reject(c.preserve_final && (!is_resume || c.lesson.is_none() || has_trans || c.center_adv || c.rehearsal_epochs.is_some() || has_arch), "final private-life capture requires a sealed --resume-cycle with --lesson and no objective, food-delay, replay or actor-credit override")?;
    reject(
        c.objective_from.is_some() && (!is_resume || c.food_after.is_some()),
        "objective transition requires --resume-cycle without a food-delay override",
    )?;
    reject(
        c.temperature.is_some() && (!is_resume || c.previous.is_none() || c.lesson.is_none() || has_trans),
        "sampling temperature requires an existing compatible --resume-cycle with --lesson",
    )?;
    reject(
        c.rehearsal_epochs.is_some() && !sealed_grab,
        "acquisition rehearsal requires a sealed GrabFood --resume-cycle without an objective or food-delay transition",
    )?;
    reject(has_arch && (c.archived_manifest.is_none() || c.archived_epochs.is_none() || !sealed_grab || c.rehearsal_epochs.is_some()), "archived success replay needs both archive flags and a sealed GrabFood resume, without other practice or objective overrides")?;
    reject(
        c.center_adv && (!sealed_grab || c.rehearsal_epochs.is_some() || has_arch),
        "actor advantage centering requires a sealed GrabFood --resume-cycle without other overrides",
    )?;
    if mode == "--pilot" || mode == "--teacher-pilot" {
        reject(c.food_after.is_some(), "food availability is only supported in cycle mode")?;
        let r = if mode == "--teacher-pilot" {
            let fs = fseed.unwrap_or(c.seed);
            match c.lesson {
                Some(l) => app::run_foundation_teacher_pilot_with_lesson(&c.output, c.seed, fs, ticks, l, fpos)?,
                None => app::run_foundation_teacher_pilot_with_scenario(&c.output, c.seed, fs, ticks, fpos)?,
            }
        } else {
            reject(fseed.is_some() || fpos.is_some(), "founder seed and food position overrides need a teacher pilot")?;
            reject(c.lesson.is_some(), "lesson requires a teacher pilot")?;
            app::run_foundation_training_pilot(&c.output, c.seed, ticks)?
        };
        return show_pretty(&r);
    }
    reject(fseed.is_some() || fpos.is_some(), "founder seed and food position overrides need a teacher pilot")?;
    // The production runtime and replay buffers have large debug-build
    // stack frames on Windows. Keep the CLI's main thread small.
    let r = worker("foundation-training-cycle", "training cycle thread panicked", move || run_cycle_worker(c))?;
    show_pretty(&r)?;
    reject(
        r.food_available_world_tick.is_some() && !r.delayed_food_gate_passed,
        "delayed-food survival/meal gate failed; trained checkpoint retained in cycle directory",
    )
}

fn parse_lesson(value: &str) -> Result<Lesson, &'static str> {
    match value {
        "grab_food" => Ok(Lesson::GrabFood),
        "eat_held_food" => Ok(Lesson::EatHeldFood),
        "eat_reachable_food" => Ok(Lesson::EatReachableFood),
        "feeding" => Ok(Lesson::Feeding),
        "relocated_food" => Ok(Lesson::RelocatedFood),
        "obstacle_navigation" => Ok(Lesson::ObstacleNavigation),
        "hazard_avoidance" => Ok(Lesson::HazardAvoidance),
        "recovery" => Ok(Lesson::Recovery),
        "vision_search" => Ok(Lesson::VisionSearch),
        "maze_navigation" => Ok(Lesson::MazeNavigation),
        "vocabulary_reception" => Ok(Lesson::VocabularyReception),
        "vocabulary_production" => Ok(Lesson::VocabularyProduction),
        _ => Err("unknown teacher lesson"),
    }
}

#[derive(Default, serde::Serialize)]
struct EatTargetCounts {
    trained_commands: u64,
    bootstrap_commands: u64,
    unclassified_commands: u64,
}

fn inspect_cycle(directory: &Path) -> Res {
    let receipt: Option<app::FoundationCycleReceipt> = read_opt_json(&directory.join("cycle.json"))?;
    let trained_rows = receipt.as_ref().map(|r| r.training_ticks);
    let refs: Option<Vec<app::FoundationReplayRecordRef>> = read_opt_json(&directory.join("replay-manifest.json"))?;
    let replay_dir = directory.join("replay");
    let files = if let Some(rs) = &refs {
        rs.iter().map(|r| replay_dir.join(r.file_name())).collect()
    } else {
        let mut fs: Vec<_> = std::fs::read_dir(&replay_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(std::ffi::OsStr::to_str)
                    .is_some_and(|n| n.starts_with("replay-") && n.ends_with(".bin.zst"))
            })
            .collect();
        fs.sort();
        fs
    };
    reject(files.is_empty(), "cycle has no replay records")?;
    let mut eat_targets: BTreeMap<Option<u64>, EatTargetCounts> = BTreeMap::new();
    let (mut rep_only, mut consumed_events, mut last_seg, mut last_tick) = (0_usize, 0_u64, 0_u64, 0_u64);
    let (mut first_consumed, mut init_e, mut final_e, mut min_e) = (None, None, None, f32::INFINITY);
    for (index, path) in files.iter().enumerate() {
        let reference = refs.as_ref().map(|rs| &rs[index]);
        let bytes = std::fs::read(path)?;
        if let Some(r) = reference {
            reject(r.record_index != index as u64, "replay manifest index is discontinuous")?;
            let bad = bytes.len() as u64 != r.encoded_bytes || blake3::hash(&bytes).as_bytes() != &r.digest;
            reject(bad, "replay record digest mismatch")?;
        }
        let dec = zstd::stream::read::Decoder::new(std::io::Cursor::new(bytes))?;
        let record: app::FoundationReplayRecord = bincode::serde::decode_from_std_read(
            &mut dec.take(268_435_457),
            bincode::config::standard().with_limit::<268435456>(),
        )?;
        let bad_id = record.record_index != index as u64
            || reference.is_some_and(|r| record.tick != r.tick || record.segment != r.segment)
            || (index > 0 && record.tick <= last_tick);
        reject(bad_id, "replay record identity mismatch")?;
        (last_tick, last_seg) = (record.tick, record.segment);
        let mut count_eat = |action, target: Option<alife_core::WorldEntityId>| {
            if action != alife_world::HeadlessActionIds::EAT {
                return;
            }
            let c = eat_targets.entry(target.map(alife_core::WorldEntityId::raw)).or_default();
            match trained_rows {
                Some(rows) if index < rows => c.trained_commands += 1,
                Some(_) => c.bootstrap_commands += 1,
                None => c.unclassified_commands += 1,
            }
        };
        if let Some(bundle) = record.patch.selected_bundle() {
            // The representative can hide concurrent Eat, or name another target.
            // An explicitly empty bundle must not fall back to the representative.
            for cmd in &bundle.channels {
                count_eat(cmd.primitive, cmd.target.and_then(|t| t.entity));
            }
        } else {
            rep_only += 1;
            let rep = &record.patch.decision().selected_action;
            count_eat(rep.action_id, rep.target_entity);
        }
        let outcome = record.patch.outcome();
        let consumed = alife_core::PhysicalContactKind::Consumed;
        let hit = outcome.physical.contact == consumed
            || outcome
                .joint
                .as_ref()
                .is_some_and(|j| j.channel_outcomes.iter().any(|c| c.physical.contact == consumed));
        if hit {
            consumed_events += 1;
            first_consumed.get_or_insert(outcome.outcome_tick.raw());
        }
        let phys = outcome.measured_physiology.ok_or("replay record lacks measured physiology")?;
        init_e.get_or_insert(phys.before.body.energy);
        min_e = min_e.min(phys.before.body.energy).min(phys.after.body.energy);
        final_e = Some(phys.after.body.energy);
    }
    let r = receipt.as_ref();
    if let Some(r) = r {
        let bad_r = r.training_ticks.checked_add(usize::from(r.terminal_death_tick.is_none())) != Some(files.len())
            || r.consumed_events != consumed_events
            || r.first_consumed_world_tick != first_consumed;
        reject(bad_r, "cycle receipt disagrees with sealed replay")?;
        let bad_gate = r.food_available_world_tick.is_some_and(|a| {
            r.delayed_food_gate_passed
                != (r.terminal_death_tick.is_none()
                    && first_consumed.is_some_and(|m| m > a)
                    && r.food_available_elapsed_seconds.is_some())
        });
        reject(bad_gate, "delayed-food gate receipt disagrees with sealed replay")?;
    }
    let by_target: Vec<_> = eat_targets
        .iter()
        .map(|(target, counts)| serde_json::json!({"target_entity": target, "counts": counts}))
        .collect();
    show_pretty(&serde_json::json!({
        "records": files.len(), "last_world_tick": last_tick,
        "cycle_world_ticks": r.map(|r| r.world_ticks_elapsed),
        "simulated_minutes": last_tick as f64 / 1200.0, "waking_segments": last_seg + 1,
        "consumed_events": consumed_events, "first_consumed_tick": first_consumed,
        "food_available_world_tick": r.and_then(|r| r.food_available_world_tick),
        "food_available_elapsed_seconds": r.and_then(|r| r.food_available_elapsed_seconds),
        "initial_energy": init_e, "minimum_waking_energy": min_e,
        "final_energy": final_e, "cycle_final_energy": r.map(|r| r.final_energy),
        "cycle_completed": r.is_some(), "terminal_death_tick": r.and_then(|r| r.terminal_death_tick),
        "delayed_food_gate_passed": r.map(|r| r.delayed_food_gate_passed),
        "manifest_complete": refs.is_some(),
        // Target IDs are observations, not food/speaker labels or meal evidence.
        "eat_targeting": { "representative_only_records": rep_only, "selected_commands_by_target": by_target },
    }))
}

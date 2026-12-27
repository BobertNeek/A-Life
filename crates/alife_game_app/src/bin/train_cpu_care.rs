//! Explicit CPU continuation using the existing held/reachable/feeding/blocked-route lessons.

use alife_game_app as app;
use alife_training::cpu::CpuReplayExecution;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

type Res = Result<(), Box<dyn std::error::Error>>;

const VALUE_FLAGS: &str = "--previous --output --seed-history --seed --lesson --decisions --temperature --replay-execution --layout-json --food-offset-x --food-offset-z --food-need-condition";

fn print_json(v: &impl serde::Serialize) -> Res {
    println!("{}", serde_json::to_string(v)?);
    Ok(())
}

fn set_flag(slot: &mut bool, err: &'static str) -> Res {
    if *slot {
        return Err(err.into());
    }
    *slot = true;
    Ok(())
}

fn main() -> Res {
    // Cooperative predecessors validate full round proofs. Use the same bounded
    // offline stack as the round CLI on Windows' smaller executable main stack.
    #[cfg(windows)]
    {
        std::thread::Builder::new()
            .name("cpu-care".into())
            .stack_size(32 * 1024 * 1024)
            .spawn(|| run().map_err(|e| e.to_string()))?
            .join()
            .map_err(|_| "CPU care worker panicked; retained output requires inspection")??;
        Ok(())
    }
    #[cfg(not(windows))]
    run()
}

fn run() -> Res {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let strs: Vec<&str> = args.iter().map(String::as_str).collect();
    if strs.first() == Some(&"--initialize-founder") {
        let ["--initialize-founder", "--output", out, "--seed", seed, options @ ..] = strs.as_slice() else {
            return Err(
                "construction only: --initialize-founder --output NEW_SOURCE --seed SEED [--sensor-profile NAME]"
                    .into(),
            );
        };
        let r = match options {
            [] => app::initialize_cpu_care_founder(Path::new(out), seed.parse()?)?,
            ["--sensor-profile", name] => app::initialize_cpu_care_founder_for_profile(
                Path::new(out),
                seed.parse()?,
                app::parse_fresh_care_sensor_profile(name)?,
            )?,
            _ => return Err("founder construction forbids training or continuation arguments".into()),
        };
        return print_json(&r);
    }
    match strs.as_slice() {
        ["--validate-output", p] => return print_json(&app::validate_cpu_care_output(Path::new(p))?),
        ["--reconcile-pending", p] => return print_json(&app::reconcile_cpu_care_attempt(Path::new(p))?),
        _ => {}
    }
    let (mut iter, mut values) = (args.into_iter(), BTreeMap::new());
    let (mut fixture, mut known_exclusions, mut record_diagnostic_replay) = (false, false, false);
    while let Some(key) = iter.next() {
        match key.as_str() {
            "--help" | "-h" => {
                println!("Construction only: train_cpu_care --initialize-founder --output NEW_SOURCE --seed SEED [--sensor-profile grounded-terrain-vision-v1|grounded-terrain-motion-v3]. Creates an untrained founder with zero world steps and zero optimizer updates.");
                println!("train_cpu_care --previous FINAL_PORTABLE_OR_CPU_SOURCE --output NEW_CPU_LANE/NEW_EPISODE --seed-history EXACT_HISTORY --seed EXPLICIT_NEW_SEED --lesson eat_held_food|eat_reachable_food|feeding|obstacle_navigation|relocated_food --decisions 1..128 [--temperature 1] [--food-need-condition newborn_v1|ordinary_healthy_aging_v1] [--food-offset-x X --food-offset-z Z] [--layout-json JSON] [--known-exclusions] [--record-diagnostic-replay]\n\nThe opt-in ordinary healthy aging condition applies only to Feeding/RelocatedFood and preserves their geometry and cues.\n\nBulky raw diagnostic replay is opt-in; in-memory training and checkpoint state are unchanged.\n\nDevelopment only: --fixture replaces --previous and --seed-history. No GPU/device is created. New prepared episode body/private cognition; full inherited founder and actor/value Adam state. A separate original individual archive remains required. No automatic curriculum progression or terminal GPU individual restore is claimed.");
                println!("\nFood offsets are feeding-only world X/Z displacements from the founder, with finite distance 0.5..=8 world units.");
                println!("\n--replay-execution reference|cadence-csr selects offline CPU training replay only. Reference is default; collection remains Reference. This does not accelerate GPU PPO.");
                return Ok(());
            }
            "--fixture" => set_flag(&mut fixture, "duplicate --fixture")?,
            "--record-diagnostic-replay" => {
                set_flag(&mut record_diagnostic_replay, "duplicate diagnostic recording flag")?
            }
            "--known-exclusions" => set_flag(&mut known_exclusions, "duplicate admission flag")?,
            k if VALUE_FLAGS.split(' ').any(|f| f == k) => {
                let value = iter.next().ok_or("missing argument value")?;
                if values.insert(key, value).is_some() {
                    return Err("duplicate argument".into());
                }
            }
            _ => return Err(format!("unknown CPU care argument {key}").into()),
        }
    }
    let mut val = |k: &str| values.remove(k);
    let execution = match val("--replay-execution").as_deref() {
        None | Some("reference") => CpuReplayExecution::Reference,
        Some("cadence-csr") => CpuReplayExecution::CadenceCsr,
        _ => return Err("--replay-execution must be reference or cadence-csr".into()),
    };
    let lesson = match val("--lesson").as_deref() {
        Some("eat_held_food") => app::FoundationTeacherLesson::EatHeldFood,
        Some("eat_reachable_food") => app::FoundationTeacherLesson::EatReachableFood,
        Some("feeding") => app::FoundationTeacherLesson::Feeding,
        Some("obstacle_navigation") => app::FoundationTeacherLesson::ObstacleNavigation,
        Some("relocated_food") => app::FoundationTeacherLesson::RelocatedFood,
        _ => return Err("an explicit supported care lesson is required".into()),
    };
    let food_offset = match (val("--food-offset-x"), val("--food-offset-z")) {
        (None, None) => None,
        (Some(x), Some(z)) => Some([x.parse()?, z.parse()?]),
        _ => return Err("--food-offset-x and --food-offset-z must be supplied together".into()),
    };
    let request = app::CpuCareRequest {
        food_offset,
        layout: val("--layout-json").map(|v| serde_json::from_str(&v)).transpose()?,
        previous: val("--previous").map(PathBuf::from),
        output: val("--output").ok_or("--output required")?.into(),
        seed: val("--seed").ok_or("--seed required")?.parse()?,
        decisions: val("--decisions").ok_or("--decisions required")?.parse()?,
        temperature: val("--temperature").as_deref().unwrap_or("1").parse()?,
        seed_history: val("--seed-history").map(PathBuf::from),
        lesson,
        food_need_condition: val("--food-need-condition").as_deref().unwrap_or("newborn_v1").parse()?,
        fixture,
        known_exclusions,
        record_diagnostic_replay,
    };
    print_json(&app::run_cpu_care_with_replay_execution(request, execution)?)
}

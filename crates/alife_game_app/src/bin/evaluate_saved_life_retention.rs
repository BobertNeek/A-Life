//! Frozen-head saved-life evaluation. Publishes only its advanced copy endpoint, never the source store.

use std::{ffi::OsString, io::Read, path::PathBuf};

const USAGE: &str = "usage: evaluate_saved_life_retention CURRENT OUTPUT REQUEST.json";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--capabilities" {
        println!(
            "{}",
            serde_json::json!({
                "kind":"saved-life-retention-v2", "request_schema":2,
                "restores_saved_life":true, "requires_saved_sampling_stream":true,
                "offline_optimizer_updates":false, "offline_value_updates":false,
                "explicit_direct_weight_calibration":true, "navigation_tasks": ["moving_prey", "autonomous_prey", "l_corner", "two_turn_maze"],
                "moving_prey_scope":"externally propelled edible food proxy, not autonomous prey ecology",
                "autonomous_prey_scope":"persistent native ecological critter with independent reactive fleeing and wandering; not a second neural learner",
                "ordinary_private_learning_active":true, "requires_prior_off":true,
                "rejects_existing_teacher_cues":true, "allows_passive_label_only_teacher_objects":true,
                "preserves_final_private_current":true, "requires_admitted_or_fresh_session_nonce":true, "restore_only_bounds":[0,0],
                "max_decisions":256, "max_world_ticks":8192, "max_deadline_seconds":600
            })
        );
        return Ok(());
    }
    let [source, output, req_path]: [OsString; 3] =
        args.try_into().ok().filter(|a: &[OsString; 3]| !a.iter().any(|s| s.is_empty())).ok_or(USAGE)?;
    let (source, output) = (PathBuf::from(source), PathBuf::from(output));
    // Bound request parsing too, before any checkpoint read or output creation.
    let mut bytes = Vec::new();
    std::fs::File::open(req_path)?.take(262145).read_to_end(&mut bytes)?;
    if bytes.len() > 262144 {
        return Err("retention request exceeds 262144 bytes".into());
    }
    let request: alife_game_app::SavedLifeRetentionRequest = serde_json::from_slice(&bytes)?;
    let result = std::thread::Builder::new()
        .name("saved-life-retention".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            alife_game_app::evaluate_saved_life_retention(&source, &output, request).map_err(|e| e.to_string())
        })?
        .join()
        .map_err(|_| "saved-life retention worker panicked")??;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

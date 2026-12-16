//! One explicit care round. No accepted-source search, concurrency or promotion.

use alife_game_app::{
    cpu_care_round_summary, prepare_cpu_care_round, run_cpu_care_round, CpuCareRoundPlanV1, CpuCareRoundSpecV1,
    CPU_CARE_FRESHNESS_UNKNOWN_CLAIM_SCOPE,
};
use alife_training::cpu::{materialize_cpu_cooperative_source, read_cpu_cooperative_round};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Res<T> {
    if fs::symlink_metadata(path)?.len() > 16 * 1024 * 1024 {
        return Err("care round JSON exceeds16 MiB".into());
    }
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn add_unknown_freshness_context(value: &mut serde_json::Value, known_exclusions: bool) {
    if known_exclusions {
        value["known_exclusions"] = serde_json::json!(true);
        value["seed_admission"] = serde_json::json!({"policy":"known-exclusions","historical_freshness":"unknown"});
        value["claim_scope"] = serde_json::json!(CPU_CARE_FRESHNESS_UNKNOWN_CLAIM_SCOPE);
    }
}

fn main() -> Res {
    // Native checkpoint reconstruction and recurrent PPO need more stack than
    // the Windows executable's main thread. Bound it explicitly as other
    // offline care tools do; RUST_MIN_STACK does not resize the main thread.
    std::thread::Builder::new()
        .name("cpu-care-round".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(|| run().map_err(|e| e.to_string()))?
        .join()
        .map_err(|_| "CPU care round worker panicked; retained output requires inspection")??;
    Ok(())
}

fn run() -> Res {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "--help".into());
    if matches!(command.as_str(), "--help" | "-h") {
        println!("train_cpu_care_round plan --spec RECIPE.json --output SEALED_PLAN.json\ntrain_cpu_care_round run --plan SEALED_PLAN.json\ntrain_cpu_care_round inspect --result ROUND_DIR/learner\ntrain_cpu_care_round export-source --source EXACT_NATIVE_SOURCE --result ROUND_DIR/learner --output NEW_NATIVE_SOURCE\ntrain_cpu_care_round evaluate --spec ASSESSMENT.json\n\nV1 serially collects explicit care lessons under one frozen native CPU source and isolated deterministic_v1 priors, then invokes one central learner. Export carries full founder/Adam state into fresh lives only; private archives are never transplanted. Assessment uses declared held-out seeds with teachers/prior removed and no offline updates. Reuse the same binary and plan for collection retry. Incomplete private lives remain preserved and are never automatically restarted. No accepted brain is selected or promoted. Serial collection is a parity control; the separate comparison command executes serial learning too. These mechanisms alone do not establish synergy.");
        return Ok(());
    }
    let mut values = BTreeMap::new();
    while let Some(key) = args.next() {
        if !"--spec --output --plan --result --source".split(' ').any(|f| f == key) {
            return Err(format!("unknown argument {key}").into());
        }
        let value = args.next().ok_or("argument value missing")?;
        if values.insert(key, PathBuf::from(value)).is_some() {
            return Err("duplicate argument".into());
        }
    }
    let v = |k: &str| &values[k];
    let keys: Vec<&str> = values.keys().map(String::as_str).collect();
    let summary = match (command.as_str(), keys.as_slice()) {
        ("plan", ["--output", "--spec"]) => {
            let plan = prepare_cpu_care_round(read::<CpuCareRoundSpecV1>(v("--spec"))?)?;
            let mut preserved: Vec<&Path> = plan.seed_evidence_sha256.keys().map(PathBuf::as_path).collect();
            preserved.push(&plan.spec.previous);
            let output = alife_training::resolve_isolated_training_output(v("--output"), preserved)?;
            if output.starts_with(&plan.spec.output) || plan.spec.output.starts_with(&output) {
                return Err("sealed plan file must live outside its new round output directory".into());
            }
            let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&output)?;
            file.write_all(&serde_json::to_vec_pretty(&serde_json::to_value(&plan)?)?)?;
            file.sync_all()?;
            let mut s = serde_json::json!({
                "plan": output, "plan_sha256": plan.payload_sha256, "output": plan.spec.output,
                "collectors": plan.assignments.len(), "prior": "deterministic_v1",
                "prior_provider_identity": plan.prior_provider_identity,
            });
            add_unknown_freshness_context(&mut s, plan.spec.known_exclusions);
            s
        }
        ("run", ["--plan"]) => {
            let plan: CpuCareRoundPlanV1 = read(v("--plan"))?;
            let learner = plan.spec.output.join("learner");
            let mut s = cpu_care_round_summary(&run_cpu_care_round(&plan)?, &learner);
            add_unknown_freshness_context(&mut s, plan.spec.known_exclusions);
            s
        }
        ("inspect", ["--result"]) => {
            let result = read_cpu_cooperative_round(v("--result"))?;
            let mut s = cpu_care_round_summary(&result, v("--result"));
            s["member_historical_freshness"] = serde_json::json!("unasserted");
            s["claim_scope"] = serde_json::json!("generic core result does not attest member historical freshness; no claim of unseen-seed generalization or synergy");
            s
        }
        ("export-source", ["--output", "--result", "--source"]) => {
            let r = materialize_cpu_cooperative_source(v("--source"), v("--result"), v("--output"))?;
            serde_json::json!({
                "output": v("--output"), "mode": r["mode"], "policy_version": r["policy_version"],
                "actor_optimizer_step": r["actor_optimizer_step"], "value_optimizer_step": r["value_optimizer_step"],
                "consumed_seed_ranges": r["consumed_seed_ranges"],
                "member_historical_freshness": r["member_historical_freshness"],
                "claim_scope": "generic founder export does not attest member historical freshness; no claim of unseen-seed generalization or synergy",
                "private_lifetime_continuation": "none; fresh lives only", "promotion": "none",
            })
        }
        ("evaluate", ["--spec"]) => alife_game_app::evaluate_cpu_care(read(v("--spec"))?)?,
        _ => return Err("expected documented plan, run, inspect, export-source or evaluate arguments".into()),
    };
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}

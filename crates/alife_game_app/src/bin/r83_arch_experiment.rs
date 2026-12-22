//! CLI runner for the R83 brain-architecture mutation experiment.
//!
//! Subcommands:
//!   inspect-baseline   --checkpoint <PATH> [--out <JSON>]
//!   validate-variants  --checkpoint <PATH> --spec <VARIANTS.json> --out <AUDIT.json>
//!   run-batch          --checkpoint <PATH> --jobs <JOBS.json> [--resume]

use std::{ffi::OsString, fs, path::PathBuf};

use alife_game_app::arch_mutation_experiment::{
    write_json_atomic, ExperimentTrialReport, R83GermlineFixture, TrialJobSpec, VariantSpec,
    EXPERIMENT_SCHEMA, EXPERIMENT_SCHEMA_VERSION,
};

fn report_matches_job_for_resume(
    existing: &ExperimentTrialReport,
    job: &TrialJobSpec,
    expected_checkpoint_sha256: &str,
) -> bool {
    if existing.schema != EXPERIMENT_SCHEMA || existing.schema_version != EXPERIMENT_SCHEMA_VERSION {
        return false;
    }
    if existing.survivor.checkpoint_sha256 != expected_checkpoint_sha256 {
        return false;
    }
    if existing.variant_id != job.variant.id || existing.edits != job.variant.edits {
        return false;
    }
    if existing.survivor.seed != job.seed
        || existing.survivor.ticks_requested != job.ticks
        || existing.survivor.founders_requested != job.founders
        || existing.survivor.mutations_disabled != job.mutations_disabled
    {
        return false;
    }
    if existing.gpu_telemetry.controlled_gpu_time_ns != job.controlled_gpu_time_ns
        || existing.gpu_telemetry.normal_gpu_timing != job.controlled_gpu_time_ns.is_none()
    {
        return false;
    }
    if job.controlled_gpu_time_ns == Some(0) && existing.gpu_telemetry.gpu_time_bucket_nonzero_count > 0 {
        return false;
    }
    if !existing.survivor.runtime_errors.is_empty() {
        return false;
    }
    let valid_termination = existing.survivor.ticks_executed == existing.survivor.ticks_requested
        || (existing.survivor.extinct_at_tick.is_some()
            && existing.survivor.generations.alive_at_end == 0);
    valid_termination
}

type Error = Box<dyn std::error::Error>;

const USAGE: &str = "\
Usage:
  r83_arch_experiment inspect-baseline --checkpoint <PATH> [--out <JSON>]
  r83_arch_experiment validate-variants --checkpoint <PATH> --spec <VARIANTS.json> --out <AUDIT.json>
  r83_arch_experiment run-batch --checkpoint <PATH> --jobs <JOBS.json> [--resume]
";

fn next_val(iter: &mut impl Iterator<Item = OsString>, flag: &str) -> Result<OsString, Error> {
    iter.next().filter(|v| !v.is_empty()).ok_or_else(|| format!("missing value for {flag}\n{USAGE}").into())
}

fn run_main() -> Result<(), Error> {
    let mut args = std::env::args_os().skip(1);
    let cmd = args.next().ok_or_else(|| USAGE.to_string())?;
    let cmd_str = cmd.to_str().ok_or("non-UTF-8 subcommand")?;

    let mut checkpoint: Option<PathBuf> = None;
    let mut spec_path: Option<PathBuf> = None;
    let mut jobs_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut resume = false;

    while let Some(arg) = args.next() {
        match arg.to_str().ok_or("non-UTF-8 arg")? {
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            "--checkpoint" => checkpoint = Some(PathBuf::from(next_val(&mut args, "--checkpoint")?)),
            "--spec" => spec_path = Some(PathBuf::from(next_val(&mut args, "--spec")?)),
            "--jobs" => jobs_path = Some(PathBuf::from(next_val(&mut args, "--jobs")?)),
            "--out" => out_path = Some(PathBuf::from(next_val(&mut args, "--out")?)),
            "--resume" => resume = true,
            other => return Err(format!("unknown argument '{other}'\n{USAGE}").into()),
        }
    }

    let checkpoint_path = checkpoint.ok_or_else(|| format!("--checkpoint is required\n{USAGE}"))?;
    let fixture = R83GermlineFixture::load(&checkpoint_path)?;

    match cmd_str {
        "inspect-baseline" => {
            let manifest = fixture.baseline_manifest()?;
            if let Some(out) = out_path {
                write_json_atomic(&out, &manifest)?;
            } else {
                println!("{}", serde_json::to_string_pretty(&manifest)?);
            }
        }
        "validate-variants" => {
            let spec_file = spec_path.ok_or("--spec is required for validate-variants")?;
            let out_file = out_path.ok_or("--out is required for validate-variants")?;
            let specs: Vec<VariantSpec> = serde_json::from_slice(&fs::read(&spec_file)?)?;
            let mut reports = Vec::with_capacity(specs.len());
            for spec in &specs {
                reports.push(fixture.audit_variant(spec));
            }
            let payload = serde_json::json!({
                "checkpoint_sha256": fixture.checkpoint_sha256(),
                "total": reports.len(),
                "variants": reports,
            });
            write_json_atomic(&out_file, &payload)?;
        }
        "run-batch" => {
            let jobs_file = jobs_path.ok_or("--jobs is required for run-batch")?;
            let jobs: Vec<TrialJobSpec> = serde_json::from_slice(&fs::read(&jobs_file)?)?;
            let total = jobs.len();
            for (idx, job) in jobs.iter().enumerate() {
                if resume && job.out_path.exists() {
                    if let Ok(bytes) = fs::read(&job.out_path) {
                        if let Ok(existing) = serde_json::from_slice::<ExperimentTrialReport>(&bytes) {
                            if report_matches_job_for_resume(&existing, job, fixture.checkpoint_sha256()) {
                                eprintln!(
                                    "[{}/{}] SKIP verified existing {} seed={}",
                                    idx + 1,
                                    total,
                                    job.variant.id,
                                    job.seed
                                );
                                continue;
                            }
                            eprintln!(
                                "[{}/{}] RE-RUN mismatched/incomplete existing {} seed={}",
                                idx + 1,
                                total,
                                job.variant.id,
                                job.seed
                            );
                        }
                    }
                }
                eprintln!(
                    "[{}/{}] RUN {} seed={} ticks={} controlled_ns={:?}",
                    idx + 1,
                    total,
                    job.variant.id,
                    job.seed,
                    job.ticks,
                    job.controlled_gpu_time_ns
                );
                let report = fixture.run_island_trial(job)?;
                write_json_atomic(&job.out_path, &report)?;
                eprintln!(
                    "[{}/{}] DONE {} seed={} ticks={}/{} alive={} g2={} g3={} meals={} grad={} {:.1}s ({:.1} tps) errs={}",
                    idx + 1,
                    total,
                    job.variant.id,
                    job.seed,
                    report.survivor.ticks_executed,
                    report.survivor.ticks_requested,
                    report.survivor.generations.alive_at_end,
                    report.survivor.generations.gen2_born,
                    report.survivor.generations.gen3_born,
                    report.survivor.survival_and_physiology.meals_eaten,
                    report.survivor.graduation_passed,
                    report.survivor.elapsed_seconds,
                    report.gpu_telemetry.ticks_per_second,
                    report.survivor.runtime_errors.len(),
                );
            }
        }
        other => return Err(format!("unknown subcommand '{other}'\n{USAGE}").into()),
    }
    Ok(())
}

fn main() -> Result<(), Error> {
    std::thread::Builder::new()
        .name("r83-arch-experiment".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(|| run_main().map_err(|e| e.to_string()))?
        .join()
        .map_err(|_| "r83_arch_experiment worker thread panicked")??;
    Ok(())
}

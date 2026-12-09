use serde::Deserialize;
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
    path::PathBuf,
};

#[derive(Deserialize)]
struct DaemonRequest {
    op: String,
    #[serde(default)]
    population: bool,
    #[serde(default)]
    source: Option<PathBuf>,
    #[serde(default)]
    output: Option<PathBuf>,
    #[serde(default)]
    recipe_path: Option<PathBuf>,
    #[serde(default)]
    fast_metrics_only: bool,
}

fn run_daemon() -> Result<(), Box<dyn std::error::Error>> {
    let handle = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            let master = alife_gpu_backend::GpuClosedLoopBackend::new_required(
                alife_gpu_backend::GpuRuntimeProfile::production_v1(),
            )
            .map_err(|e| e.to_string())?;
            let hw = serde_json::to_value(master.hardware_receipt()).map_err(|e| e.to_string())?;
            let stdin = io::stdin();
            let mut stdout = io::stdout().lock();
            writeln!(
                stdout,
                "{}",
                serde_json::json!({"ok": true, "ready": true, "hardware": hw})
            )
            .map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())?;

            for line in stdin.lock().lines() {
                let line = line.map_err(|e| e.to_string())?;
                if line.trim().is_empty() {
                    continue;
                }
                let req: DaemonRequest = match serde_json::from_str(&line) {
                    Ok(r) => r,
                    Err(e) => {
                        writeln!(
                            stdout,
                            "{}",
                            serde_json::json!({"ok": false, "error": e.to_string()})
                        )
                        .map_err(|e| e.to_string())?;
                        stdout.flush().map_err(|e| e.to_string())?;
                        continue;
                    }
                };
                if req.op == "shutdown" {
                    writeln!(
                        stdout,
                        "{}",
                        serde_json::json!({"ok": true, "shutdown": true})
                    )
                    .map_err(|e| e.to_string())?;
                    stdout.flush().map_err(|e| e.to_string())?;
                    break;
                }
                if req.op != "run" {
                    writeln!(
                        stdout,
                        "{}",
                        serde_json::json!({"ok": false, "error": "unknown op"})
                    )
                    .map_err(|e| e.to_string())?;
                    stdout.flush().map_err(|e| e.to_string())?;
                    continue;
                }
                let res = (|| -> Result<serde_json::Value, String> {
                    let source = req.source.ok_or("missing source")?;
                    let output = req.output.ok_or("missing output")?;
                    let recipe_path = req.recipe_path.ok_or("missing recipe_path")?;
                    let mut bytes = Vec::new();
                    File::open(&recipe_path)
                        .map_err(|e| e.to_string())?
                        .take(262145)
                        .read_to_end(&mut bytes)
                        .map_err(|e| e.to_string())?;
                    if bytes.len() > 262144 {
                        return Err("oversized stage recipe".into());
                    }
                    let backend = master.new_staging_like_live().map_err(|e| e.to_string())?;
                    if req.population {
                        alife_game_app::run_qualia_population_with_backend(
                            Some(backend),
                            &source,
                            &output,
                            &bytes,
                            req.fast_metrics_only,
                        )
                    } else {
                        alife_game_app::run_qualia_stage_with_backend(
                            backend, &source, &output, &bytes,
                        )
                    }
                    .map_err(|e| e.to_string())
                })();
                match res {
                    Ok(val) => {
                        writeln!(stdout, "{}", serde_json::json!({"ok": true, "result": val}))
                            .map_err(|e| e.to_string())?;
                    }
                    Err(err) => {
                        writeln!(stdout, "{}", serde_json::json!({"ok": false, "error": err}))
                            .map_err(|e| e.to_string())?;
                    }
                }
                stdout.flush().map_err(|e| e.to_string())?;
            }
            Ok(())
        })?;
    handle.join().map_err(|_| "daemon thread panicked")??;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if let [mode] = args.as_slice() {
        if mode.as_os_str() == "--daemon" {
            return run_daemon();
        }
    }
    let (population, source, output, request) = match args.as_slice() {
        [source, output, request] => (false, source, output, request),
        [mode, source, output, request] if mode.as_os_str() == "--population" => {
            (true, source, output, request)
        }
        _ => {
            return Err(
                "usage: qualia_v3_stage [--daemon | [--population] SOURCE OUTPUT STAGE.json]"
                    .into(),
            )
        }
    };
    let mut bytes = Vec::new();
    File::open(request)?.take(262145).read_to_end(&mut bytes)?;
    if bytes.len() > 262144 {
        return Err("oversized stage recipe".into());
    }
    let source = source.clone();
    let output = output.clone();
    let result = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            if population {
                alife_game_app::run_qualia_population(&source, &output, &bytes)
            } else {
                alife_game_app::run_qualia_stage(&source, &output, &bytes)
            }
            .map_err(|e| e.to_string())
        })?
        .join()
        .map_err(|_| "native stage panicked")??;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

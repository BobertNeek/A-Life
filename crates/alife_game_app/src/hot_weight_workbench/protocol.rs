use super::*;
use serde::de::DeserializeOwned;
use serde_json::{json, value::RawValue};
use std::io::{self, BufRead, Write};

const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_RESPONSE_BYTES: usize = 128 * 1024 * 1024;
const MAX_ID: usize = 256;
const OPS: &[&str] = &[
    "capabilities",
    "load_checkpoint",
    "recover_backend",
    "list_synapses",
    "capture_cut",
    "clear_cuts",
    "patch_weights",
    "reset_weights",
    "evaluate",
    "evaluate_population",
    "export_recipe",
    "export_checkpoint",
    "ppo_init",
    "ppo_collect",
    "ppo_update",
    "ppo_rollback",
    "shutdown",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request<'a> {
    schema: u16,
    id: String,
    op: &'a str,
    #[serde(borrow)]
    args: &'a RawValue,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResetArgs {
    expected_revision: DecimalU64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeArgs {
    output_path: Option<PathBuf>,
}

fn capabilities() -> serde_json::Value {
    json!({
        "protocol_schema": 1, "supported_ops": OPS, "brain_class": "n2048",
        "marked_same_individual_only": true, "awake_continuous_wake_only": true,
        "biochemical_atp_on_awake_cuts": true,
        "vnext_neural_features": true,
        "dormant_prior_only": true, "default_controlled_gpu_time_ns": DecimalU64(DEFAULT_GPU_TIME_NS),
        "limits": {
            "max_line_bytes": MAX_LINE_BYTES, "max_response_bytes": MAX_RESPONSE_BYTES,
            "max_request_id_bytes": MAX_ID, "max_suite_rooms": MAX_ROOMS,
            "max_parallel_slots": MAX_ROOMS, "max_edits": MAX_EDITS,
            "max_decisions": MAX_DECISIONS, "max_world_ticks": 8192, "max_pre_step_ticks": 256,
            "max_cuts_per_session": MAX_CUTS, "max_vram_snapshot_cache_bytes": DecimalU64(MAX_CACHE_BYTES),
        }
    })
}

pub fn run_daemon() -> std::result::Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    if let Some(arg) = args.next() {
        if arg == "--capabilities" && args.next().is_none() {
            let mut stdout = io::stdout().lock();
            serde_json::to_writer(&mut stdout, &capabilities()).map_err(|e| e.to_string())?;
            return writeln!(stdout).map_err(|e| e.to_string());
        }
        return Err("usage: hot_weight_workbench [--capabilities]".into());
    }
    run_daemon_with_io(
        io::stdin().lock(),
        io::stdout().lock(),
        HotWeightWorkbenchConfig::default(),
    )
    .map_err(|error| error.to_string())
}

pub fn run_daemon_with_io(
    reader: impl BufRead,
    mut writer: impl Write,
    config: HotWeightWorkbenchConfig,
) -> io::Result<()> {
    let mut reader = reader;
    let mut line = Vec::new();
    let mut workbench = HotWeightWorkbench::new(config);
    while let Some(oversized) = read_bounded_line(&mut reader, &mut line)? {
        if oversized {
            write_error(
                &mut writer,
                None,
                &Error::request("request line exceeds the byte limit"),
            )?;
            continue;
        }
        let req: Request<'_> = match serde_json::from_slice(&line) {
            Ok(request) => request,
            Err(error) => {
                write_error(&mut writer, None, &Error::request(error))?;
                continue;
            }
        };
        if req.id.is_empty() || req.id.len() > MAX_ID {
            write_error(
                &mut writer,
                None,
                &Error::request("request ID is outside its byte limit"),
            )?;
            continue;
        }
        let result = if req.schema != 1 {
            Err(Error::request("unsupported protocol schema"))
        } else {
            dispatch(&mut workbench, &mut writer, &req)
        };
        match result {
            Ok(true) => break,
            Ok(false) => {}
            Err(error) => write_error(&mut writer, Some(&req.id), &error)?,
        }
    }
    Ok(())
}

fn dispatch(
    workbench: &mut HotWeightWorkbench,
    writer: &mut impl Write,
    request: &Request<'_>,
) -> Result<bool> {
    let args = request.args;
    let id = &request.id;
    match request.op {
        "capabilities" => {
            parse::<Empty>(args)?;
            write_success(writer, id, capabilities())?;
        }
        "load_checkpoint" => write_success(writer, id, workbench.load_checkpoint(parse(args)?)?)?,
        "recover_backend" => {
            parse::<Empty>(args)?;
            write_success(writer, id, workbench.recover_backend()?)?;
        }
        "list_synapses" => write_success(writer, id, workbench.list_synapses(parse(args)?)?)?,
        "capture_cut" => write_success(writer, id, workbench.capture_cut(parse(args)?)?)?,
        "clear_cuts" => {
            parse::<Empty>(args)?;
            write_success(writer, id, workbench.clear_cuts()?)?;
        }
        "patch_weights" => write_success(writer, id, workbench.patch_weights(parse(args)?)?)?,
        "reset_weights" => {
            let args: ResetArgs = parse(args)?;
            write_success(writer, id, workbench.reset_weights(args.expected_revision)?)?;
        }
        "evaluate" => write_success(writer, id, workbench.evaluate(parse(args)?)?)?,
        "evaluate_population" => {
            write_success(writer, id, workbench.evaluate_population(parse(args)?)?)?
        }
        "export_recipe" => {
            let args: RecipeArgs = parse(args)?;
            write_success(writer, id, workbench.export_recipe(args.output_path)?)?;
        }
        "export_checkpoint" => {
            write_success(writer, id, workbench.export_checkpoint(parse(args)?)?)?
        }
        "ppo_init" => write_success(writer, id, workbench.ppo_init(parse(args)?)?)?,
        "ppo_collect" => write_success(writer, id, workbench.ppo_collect(parse(args)?)?)?,
        "ppo_update" => write_success(writer, id, workbench.ppo_update(parse(args)?)?)?,
        "ppo_rollback" => {
            parse::<Empty>(args)?;
            write_success(writer, id, workbench.ppo_rollback()?)?;
        }
        "shutdown" => {
            parse::<Empty>(args)?;
            crate::gpu_live_runtime::workbench::dump_workbench_profile();
            write_success(writer, id, json!({"status": "shutting_down"}))?;
            return Ok(true);
        }
        _ => return Err(Error::new("unsupported", "unknown workbench operation")),
    }
    Ok(false)
}

fn parse<T: DeserializeOwned>(raw: &RawValue) -> Result<T> {
    serde_json::from_str(raw.get()).map_err(Error::request)
}

fn read_bounded_line(reader: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<Option<bool>> {
    line.clear();
    let mut oversized = false;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return Ok((oversized || !line.is_empty()).then_some(oversized));
        }
        let newline = chunk.iter().position(|&byte| byte == b'\n');
        let size = newline.unwrap_or(chunk.len());
        if !oversized && line.len().saturating_add(size) <= MAX_LINE_BYTES {
            line.extend_from_slice(&chunk[..size]);
        } else {
            oversized = true;
            line.clear();
        }
        reader.consume(size + usize::from(newline.is_some()));
        if newline.is_some() {
            return Ok(Some(oversized));
        }
    }
}

#[derive(Serialize)]
struct Success<'a, T> {
    schema: u16,
    id: &'a str,
    ok: bool,
    result: T,
}

struct BoundedBuffer(Vec<u8>);
impl Write for BoundedBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.0.len().saturating_add(bytes.len()) > MAX_RESPONSE_BYTES {
            return Err(io::Error::other("response byte limit exceeded"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_success(writer: &mut impl Write, id: &str, result: impl Serialize) -> Result<()> {
    let tw = crate::gpu_live_runtime::workbench::workbench_profile_enabled()
        .then(std::time::Instant::now);
    let mut buffer = BoundedBuffer(Vec::new());
    serde_json::to_writer(
        &mut buffer,
        &Success {
            schema: 1,
            id,
            ok: true,
            result,
        },
    )
    .map_err(|error| Error::new("capacity", error))?;
    writer.write_all(&buffer.0)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    if let Some(tw) = tw {
        crate::gpu_live_runtime::workbench::WORKBENCH_PROFILE
            .json_write_ns
            .fetch_add(
                tw.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
    }
    Ok(())
}

fn write_error(writer: &mut impl Write, id: Option<&str>, error: &Error) -> io::Result<()> {
    // Bound the error envelope independently of untrusted input.
    let message: String = error.message.chars().take(1024).collect();
    serde_json::to_writer(
        &mut *writer,
        &json!({
            "schema": 1, "id": id, "ok": false,
            "error": { "code": error.code, "message": message, "field": error.field,
                "room_id": error.room_id, "previous_session_recoverable": error.previous_session_recoverable }
        }),
    )?;
    writer.write_all(b"\n")?;
    writer.flush()
}

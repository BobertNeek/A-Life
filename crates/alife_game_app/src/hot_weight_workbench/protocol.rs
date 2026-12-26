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
        "eat_interaction_protocol": alife_world::EAT_INTERACTION_PROTOCOL,
        "marked_same_individual_only": true, "awake_continuous_wake_only": true,
        "biochemical_atp_on_awake_cuts": true, "vnext_neural_features": true,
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
            let mut out = io::stdout().lock();
            serde_json::to_writer(&mut out, &capabilities()).map_err(|e| e.to_string())?;
            return writeln!(out).map_err(|e| e.to_string());
        }
        return Err("usage: hot_weight_workbench [--capabilities]".into());
    }
    run_daemon_with_io(io::stdin().lock(), io::stdout().lock(), HotWeightWorkbenchConfig::default())
        .map_err(|e| e.to_string())
}

pub fn run_daemon_with_io(
    mut reader: impl BufRead,
    mut writer: impl Write,
    config: HotWeightWorkbenchConfig,
) -> io::Result<()> {
    let (mut line, mut wb) = (Vec::new(), HotWeightWorkbench::new(config));
    while let Some(oversized) = read_bounded_line(&mut reader, &mut line)? {
        let req = if oversized {
            Err(Error::request("request line exceeds the byte limit"))
        } else {
            serde_json::from_slice::<Request<'_>>(&line).map_err(Error::request).and_then(|r| {
                ensure(!r.id.is_empty() && r.id.len() <= MAX_ID, "request ID is outside its byte limit")?;
                Ok(r)
            })
        };
        let req = match req {
            Ok(r) => r,
            Err(e) => {
                write_error(&mut writer, None, &e)?;
                continue;
            }
        };
        let res = if req.schema != 1 {
            Err(Error::request("unsupported protocol schema"))
        } else {
            dispatch(&mut wb, &mut writer, &req)
        };
        match res {
            Ok(true) => break,
            Ok(false) => {}
            Err(e) => write_error(&mut writer, Some(&req.id), &e)?,
        }
    }
    Ok(())
}

fn dispatch(wb: &mut HotWeightWorkbench, w: &mut impl Write, req: &Request<'_>) -> Result<bool> {
    let (a, id) = (req.args, req.id.as_str());
    macro_rules! reply {
        (empty => $v:expr) => {{
            parse::<Empty>(a)?;
            write_success(w, id, $v)?;
        }};
        ($v:expr) => {
            write_success(w, id, $v)?
        };
    }
    match req.op {
        "capabilities" => reply!(empty => capabilities()),
        "load_checkpoint" => reply!(wb.load_checkpoint(parse(a)?)?),
        "recover_backend" => reply!(empty => wb.recover_backend()?),
        "list_synapses" => reply!(wb.list_synapses(parse(a)?)?),
        "capture_cut" => reply!(wb.capture_cut(parse(a)?)?),
        "clear_cuts" => reply!(empty => wb.clear_cuts()?),
        "patch_weights" => reply!(wb.patch_weights(parse(a)?)?),
        "reset_weights" => reply!(wb.reset_weights(parse::<ResetArgs>(a)?.expected_revision)?),
        "evaluate" => reply!(wb.evaluate(parse(a)?)?),
        "evaluate_population" => reply!(wb.evaluate_population(parse(a)?)?),
        "export_recipe" => reply!(wb.export_recipe(parse::<RecipeArgs>(a)?.output_path)?),
        "export_checkpoint" => reply!(wb.export_checkpoint(parse(a)?)?),
        "ppo_init" => reply!(wb.ppo_init(parse(a)?)?),
        "ppo_collect" => reply!(wb.ppo_collect(parse(a)?)?),
        "ppo_update" => reply!(wb.ppo_update(parse(a)?)?),
        "ppo_rollback" => reply!(empty => wb.ppo_rollback()?),
        "shutdown" => {
            parse::<Empty>(a)?;
            crate::gpu_live_runtime::workbench::dump_workbench_profile();
            write_success(w, id, json!({"status": "shutting_down"}))?;
            return Ok(true);
        }
        _ => return Err(Error::new("unsupported", "unknown workbench operation")),
    }
    Ok(false)
}

fn parse<T: DeserializeOwned>(raw: &RawValue) -> Result<T> {
    req(serde_json::from_str(raw.get()))
}

fn read_bounded_line(reader: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<Option<bool>> {
    line.clear();
    let mut oversized = false;
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return Ok((oversized || !line.is_empty()).then_some(oversized));
        }
        let nl = chunk.iter().position(|&b| b == b'\n');
        let n = nl.unwrap_or(chunk.len());
        if !oversized && line.len().saturating_add(n) <= MAX_LINE_BYTES {
            line.extend_from_slice(&chunk[..n]);
        } else {
            oversized = true;
            line.clear();
        }
        reader.consume(n + usize::from(nl.is_some()));
        if nl.is_some() {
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

pub(super) fn write_success(w: &mut impl Write, id: &str, result: impl Serialize) -> Result<()> {
    let tw = crate::gpu_live_runtime::workbench::workbench_profile_enabled().then(std::time::Instant::now);
    let mut buf = BoundedBuffer(Vec::new());
    serde_json::to_writer(&mut buf, &Success { schema: 1, id, ok: true, result })
        .map_err(|e| Error::new("capacity", e))?;
    w.write_all(&buf.0)?;
    w.write_all(b"\n")?;
    w.flush()?;
    if let Some(tw) = tw {
        crate::gpu_live_runtime::workbench::WORKBENCH_PROFILE
            .json_write_ns
            .fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(())
}

pub(super) fn write_error(w: &mut impl Write, id: Option<&str>, error: &Error) -> io::Result<()> {
    // Bound the error envelope independently of untrusted input.
    let msg: String = error.message.chars().take(1024).collect();
    serde_json::to_writer(
        &mut *w,
        &json!({"schema": 1, "id": id, "ok": false,
        "error": {"code": error.code, "message": msg, "field": error.field,
            "room_id": error.room_id, "previous_session_recoverable": error.previous_session_recoverable}}),
    )?;
    w.write_all(b"\n")?;
    w.flush()
}

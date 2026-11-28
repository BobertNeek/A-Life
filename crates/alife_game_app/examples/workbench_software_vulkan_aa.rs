//! Detached validation only. The production hot_weight_workbench binary is unchanged.
//! One explicit CPU Vulkan test adapter; one copied source, one room, one cut, two frozen steps.
#[cfg(not(all(target_os = "linux", feature = "hot-weight-workbench", feature = "gpu-tests")))]
compile_error!("this Linux validation example requires hot-weight-workbench,gpu-tests");

#[cfg(all(target_os = "linux", feature = "hot-weight-workbench", feature = "gpu-tests"))]
mod launcher {
    use alife_game_app::hot_weight_workbench::{
        run_daemon_with_io, HotWeightWorkbenchConfig,
    };
    use serde::Deserialize;
    use serde_json::{json, Value};
    use std::cell::Cell;
    use std::fs;
    use std::io::{self, BufRead, Read, Write};
    use std::os::unix::fs::MetadataExt;
    use std::path::{Path, PathBuf};

    const MAX_REQUEST: u64 = 4096;
    const MAX_RESPONSE: usize = 1024 * 1024;
    const CUT: &str = "same-cut";
    const ROOM: &str = "same-room";

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Wire {
        schema: u16,
        id: String,
        op: String,
        args: Value,
    }

    fn bad() -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, "request outside one-room A/A test scope")
    }

    fn plan(path: &str, step: usize) -> Option<(&'static str, &'static str, Value)> {
        match step {
            0 => Some(("caps", "capabilities", json!({}))),
            1 => Some(("load", "load_checkpoint", json!({
                "checkpoint_path": path, "max_parallel_slots": 1,
                "max_vram_snapshot_cache_bytes": "0"
            }))),
            2 => Some(("cut", "capture_cut", json!({
                "cut_id": CUT, "pre_step_ticks": 0,
                "suite": [{"room_id": ROOM, "setup": {"kind": "saved_life_baseline"},
                           "assertions": [{"kind": "require_alive_at_end"}]}]
            }))),
            3 | 4 => Some((if step == 3 { "a-first" } else { "a-repeat" }, "evaluate", json!({
                "cut_id": CUT, "plasticity_mode": "frozen", "max_decisions": 1,
                "max_world_ticks": 1, "controlled_gpu_time_ns": "1000000",
                "include_decision_traces": true, "capture_activations": true
            }))),
            _ => None,
        }
    }

    fn admits(path: &str, step: usize, request: &Wire, original_ok: bool) -> io::Result<&'static str> {
        if request.schema != 1 { return Err(bad()); }
        if request.id == "stop" && request.op == "shutdown" && request.args == json!({}) {
            return Ok("stop");
        }
        if original_ok {
            if let Some((id, op, args)) = plan(path, step) {
                if request.id == id && request.op == op && request.args == args {
                    return Ok(id);
                }
            }
        }
        Err(bad())
    }

    struct Input<'a, R> {
        inner: R,
        path: &'a str,
        last_ok: &'a Cell<bool>,
        pending: &'a Cell<Option<&'static str>>,
        step: usize,
        line: Vec<u8>,
        offset: usize,
        stopped: bool,
    }

    impl<R: BufRead> BufRead for Input<'_, R> {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            if self.offset != self.line.len() {
                return Ok(&self.line[self.offset..]);
            }
            if self.stopped { return Ok(&[]); }
            self.line.clear();
            self.offset = 0;
            let n = (&mut self.inner).take(MAX_REQUEST + 1).read_until(b'\n', &mut self.line)?;
            if n == 0 { return Err(io::Error::from(io::ErrorKind::UnexpectedEof)); }
            if n as u64 > MAX_REQUEST || self.line.last() != Some(&b'\n') {
                return Err(bad());
            }
            let wire: Wire = serde_json::from_slice(&self.line).map_err(|_| bad())?;
            // Compare typed fields and relay the exact original request bytes. The native
            // producer independently validates its operation and typed arguments.
            let expected = admits(self.path, self.step, &wire, self.last_ok.get())?;
            if self.pending.get().is_some() { return Err(bad()); }
            if expected == "load" { disposable_copy(Path::new(self.path))?; }
            self.stopped = expected == "stop";
            self.step += 1;
            self.last_ok.set(false);
            self.pending.set(Some(expected));
            Ok(&self.line)
        }
        fn consume(&mut self, n: usize) {
            self.offset = self.offset.saturating_add(n).min(self.line.len());
        }
    }

    impl<R: BufRead> Read for Input<'_, R> {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            let data = self.fill_buf()?;
            let n = data.len().min(out.len());
            out[..n].copy_from_slice(&data[..n]);
            self.consume(n);
            Ok(n)
        }
    }

    fn decimal(value: &Value) -> bool {
        value.as_str().is_some_and(|text| {
            text.parse::<u64>().is_ok_and(|n| n.to_string() == text)
        })
    }

    fn text(value: &Value) -> bool {
        value.as_str().is_some_and(|s| !s.is_empty())
    }

    fn hex_digest(value: &Value) -> bool {
        value.as_str().is_some_and(|s| s.len() == 64
            && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
    }

    fn valid_success(id: &str, r: &Value) -> bool {
        if !r.is_object() { return false; }
        match id {
            "caps" => r["protocol_schema"].as_u64() == Some(1)
                && r["brain_class"] == "n2048"
                && r["marked_same_individual_only"] == true
                && r["awake_continuous_wake_only"] == true
                && r["dormant_prior_only"] == true
                && r["limits"]["max_parallel_slots"].as_u64() == Some(64)
                && r["supported_ops"].as_array().is_some_and(|ops| ops.len() == 11),
            "load" => r["revision"] == "0" && r["admitted_wave_slots"].as_u64() == Some(1)
                && decimal(&r["world_tick"]) && decimal(&r["organism_id"])
                && hex_digest(&r["source_sha256"]) && hex_digest(&r["base_phenotype_hash"])
                && r["hardware"]["backend_api"] == "vulkan"
                && text(&r["hardware"]["adapter_name"]),
            "cut" => r["cut_id"] == CUT && r["captured_at_revision"] == "0"
                && r["room_count"].as_u64() == Some(1) && r["pin_eligible"] == true
                && r["room_ticks"].as_object().is_some_and(|ticks| ticks.len() == 1)
                && decimal(&r["room_ticks"][ROOM]),
            "a-first" | "a-repeat" => r["cut_id"] == CUT && r["revision"] == "0"
                && r["plasticity_mode"] == "frozen"
                && r["admitted_wave_slots"].as_u64() == Some(1)
                && r["pinned_same_slot"] == true
                && r["total_rooms"].as_u64() == Some(1)
                && r["rooms"].as_array().is_some_and(|rooms| rooms.len() == 1
                    && rooms[0]["room_id"] == ROOM
                    && rooms[0]["decisions_executed"].as_u64() == Some(1)
                    && rooms[0]["world_ticks_executed"].as_u64() == Some(1)
                    && rooms[0]["decision_traces"].as_array().is_some_and(|a| a.len() == 1)
                    && rooms[0]["activations"].as_array().is_some_and(|a| a.len() == 1)),
            "stop" => r == &json!({"status": "shutting_down"}),
            _ => false,
        }
    }

    fn classify_reply(id: &str, line: &[u8]) -> io::Result<bool> {
        let value: Value = serde_json::from_slice(line).map_err(|_| bad())?;
        if value.as_object().is_none_or(|m| m.len() != 4)
            || value["schema"].as_u64() != Some(1) || value["id"].as_str() != Some(id)
        {
            return Err(bad());
        }
        match value["ok"].as_bool() {
            Some(true) if valid_success(id, &value["result"]) => Ok(true),
            Some(false) if value["error"].as_object().is_some_and(|e| e.len() == 5)
                && text(&value["error"]["code"]) && value["error"]["message"].is_string()
                && value["error"]["previous_session_recoverable"].is_boolean() => Ok(false),
            _ => Err(bad()),
        }
    }

    // Preserve exact native NDJSON bytes. Native errors can be written in fragments;
    // only the complete flushed envelope can allow progression to the next request.
    struct Output<'a, W> {
        inner: W,
        last_ok: &'a Cell<bool>,
        pending: &'a Cell<Option<&'static str>>,
        line: Vec<u8>,
    }

    impl<W: Write> Write for Output<'_, W> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.line.len().saturating_add(bytes.len()) > MAX_RESPONSE {
                return Err(bad());
            }
            self.line.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            if self.line.last() != Some(&b'\n')
                || self.line[..self.line.len() - 1].contains(&b'\n')
            {
                return Err(bad());
            }
            self.last_ok.set(false);
            let id = self.pending.take().ok_or_else(bad)?;
            let ok = classify_reply(id, &self.line)?;
            self.inner.write_all(&self.line)?;
            self.inner.flush()?;
            self.line.clear();
            self.last_ok.set(ok);
            Ok(())
        }
    }

    fn disposable_copy(name: &Path) -> io::Result<String> {
        let root = name.parent().ok_or_else(bad)?;
        if !name.is_absolute()
            || name.canonicalize()? != name
            || name.file_name().and_then(|s| s.to_str()) != Some("source.alife-checkpoint")
        {
            return Err(bad());
        }
        let file = fs::symlink_metadata(name)?;
        let dir = fs::symlink_metadata(root)?;
        if !file.is_file() || !dir.is_dir() || file.uid() != dir.uid()
            || file.nlink() != 1 || file.mode() & 0o7777 != 0o400
            || dir.mode() & 0o7777 != 0o700
        {
            return Err(bad());
        }
        name.to_str().map(str::to_owned).ok_or_else(bad)
    }

    pub(super) fn run() -> io::Result<()> {
        let mut argv = std::env::args_os().skip(1);
        let path = PathBuf::from(argv.next().ok_or_else(bad)?);
        if argv.next().is_some() { return Err(bad()); }
        let path = disposable_copy(&path)?;
        let allowed = Cell::new(true);
        let pending = Cell::new(None);
        let config = HotWeightWorkbenchConfig {
            requested_max_parallel_slots: 1,
            max_vram_snapshot_cache_bytes: 0,
            use_software_vulkan_test_adapter: true,
            growth_chunk_slots_override: Some(1),
        };
        run_daemon_with_io(
            Input {
                inner: io::stdin().lock(), path: &path, last_ok: &allowed, pending: &pending,
                step: 0, line: Vec::new(), offset: 0, stopped: false,
            },
            Output { inner: io::stdout().lock(), last_ok: &allowed, pending: &pending, line: Vec::new() },
            config,
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const SOURCE: &str = "/example/owner-only/source.alife-checkpoint";

        fn wire(id: &str, op: &str, args: Value) -> Wire {
            Wire { schema: 1, id: id.into(), op: op.into(), args }
        }

        #[test]
        fn exact_plan_and_abort() {
            for step in 0..5 {
                let (id, op, args) = plan(SOURCE, step).unwrap();
                assert_eq!(admits(SOURCE, step, &wire(id, op, args), true).unwrap(), id);
                assert_eq!(admits(SOURCE, step, &wire("stop", "shutdown", json!({})), false).unwrap(), "stop");
            }
            assert!(plan(SOURCE, 5).is_none());
        }

        #[test]
        fn rejects_larger_alternate_failed_and_edit() {
            let (id, op, args) = plan(SOURCE, 1).unwrap();
            let mut larger = args.clone();
            larger["max_parallel_slots"] = json!(2);
            assert!(admits(SOURCE, 1, &wire(id, op, larger), true).is_err());
            let mut foreign = args.clone();
            foreign["checkpoint_path"] = json!("/some/other/file");
            assert!(admits(SOURCE, 1, &wire(id, op, foreign), true).is_err());
            assert!(admits(SOURCE, 1, &wire(id, op, args), false).is_err());
            let (_, _, args) = plan(SOURCE, 4).unwrap();
            assert!(admits(SOURCE, 5, &wire("a-repeat", "evaluate", args), true).is_err());
            for op in ["patch_weights", "reset_weights", "export_checkpoint", "export_recipe"] {
                assert!(admits(SOURCE, 3, &wire("a-first", op, json!({})), true).is_err());
            }
        }

        const GOOD_CAPS: &[u8] = br#"{"schema":1,"id":"caps","ok":true,"result":{"protocol_schema":1,"brain_class":"n2048","marked_same_individual_only":true,"awake_continuous_wake_only":true,"dormant_prior_only":true,"limits":{"max_parallel_slots":64},"supported_ops":["capabilities","load_checkpoint","recover_backend","list_synapses","capture_cut","patch_weights","reset_weights","evaluate","export_recipe","export_checkpoint","shutdown"]}}"#;
        const GOOD_STOP: &[u8] = br#"{"schema":1,"id":"stop","ok":true,"result":{"status":"shutting_down"}}"#;
        const DENY_LOAD: &[u8] = br#"{"schema":1,"id":"load","ok":false,"error":{"code":"invalid_source","message":"fixture refused","field":null,"room_id":null,"previous_session_recoverable":false}}"#;

        #[test]
        fn preserves_native_envelope_and_requires_success_after_flush() {
            let gate = Cell::new(false);
            let pending = Cell::new(Some("caps"));
            let mut out = Output { inner: Vec::new(), last_ok: &gate, pending: &pending, line: Vec::new() };
            out.write_all(&GOOD_CAPS[..7]).unwrap();
            out.write_all(&GOOD_CAPS[7..]).unwrap();
            assert!(!gate.get());
            out.write_all(b"\n").unwrap();
            out.flush().unwrap();
            assert!(gate.get());
            assert_eq!(pending.get(), None);
            pending.set(Some("load"));
            gate.set(false);
            out.write_all(&DENY_LOAD[..7]).unwrap();
            out.write_all(&DENY_LOAD[7..]).unwrap();
            out.write_all(b"\n").unwrap();
            out.flush().unwrap();
            assert!(!gate.get());
            assert_eq!(pending.get(), None);
            let mut expected = Vec::new();
            expected.extend_from_slice(GOOD_CAPS);
            expected.push(b'\n');
            expected.extend_from_slice(DENY_LOAD);
            expected.push(b'\n');
            assert_eq!(out.inner, expected);
        }

        #[test]
        fn fragmented_mismatch_schema_id_and_shape_never_allow_next_request() {
            let checks: [(&'static str, &[u8]); 4] = [
                ("caps", GOOD_STOP),
                ("caps", br#"{"schema":2,"id":"caps","ok":true,"result":{}}"#),
                ("caps", br#"{"schema":1,"id":"caps","ok":true,"result":{"status":"shutting_down"}}"#),
                ("caps", br#"{"schema":1,"id":"caps","ok":false,"error":{}}"#),
            ];
            for (id, raw) in checks {
                let gate = Cell::new(false);
                let pending = Cell::new(Some(id));
                let mut out = Output { inner: Vec::new(), last_ok: &gate, pending: &pending, line: Vec::new() };
                for piece in raw.chunks(3) {
                    out.write_all(piece).unwrap();
                    assert!(!gate.get());
                }
                out.write_all(b"\n").unwrap();
                assert!(out.flush().is_err());
                assert!(!gate.get() && out.inner.is_empty());
                assert_eq!(pending.get(), None);
                let (_, op, args) = plan(SOURCE, 1).unwrap();
                assert!(admits(SOURCE, 1, &wire("load", op, args), gate.get()).is_err());
            }
        }

    }
}

#[cfg(all(target_os = "linux", feature = "hot-weight-workbench", feature = "gpu-tests"))]
fn main() -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("workbench-software-vulkan-aa-test".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(launcher::run)?
        .join()
        .map_err(|_| std::io::Error::other("workbench software test thread panicked"))?
}

//! Optional, fixed-size aggregate of existing counters. No native log output.
use crate::gpu_live_runtime::GpuLivePerformanceMetrics;
use serde_json::{json, Map, Value};
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
};

pub(crate) const MAX_PROFILE_BYTES: usize = 64 * 1024;
pub(crate) const PROFILE_FILE: &str = "runtime-profile.json";
const PEAK: &str = "sleep_journal_pending_entries_peak";

pub(crate) struct RuntimeProfile(Option<Profile>);
struct Profile {
    output: PathBuf,
    session_nonce: u64,
    measured: Option<Measurement>,
}
struct Measurement {
    observer: RuntimeMetrics,
    organism_id: u64,
    world_seed: u64,
    initial: Value,
    final_snapshot: Option<Value>,
    succeeded: bool,
}

impl RuntimeProfile {
    pub(crate) fn from_environment(output: &Path, session_nonce: u64) -> Self {
        let on = std::env::var_os("ALIFE_FOUNDATION_PROFILE").is_some();
        Self(on.then(|| Profile { output: output.to_owned(), session_nonce, measured: None }))
    }
    pub(crate) fn begin(
        &mut self,
        tick: u64,
        organism_id: u64,
        world_seed: u64,
        metrics: impl FnOnce() -> GpuLivePerformanceMetrics,
    ) {
        let Some(p) = &mut self.0 else { return };
        let mut observer = RuntimeMetrics::new(tick);
        let initial = observer.observe(tick, metrics());
        p.measured =
            Some(Measurement { observer, organism_id, world_seed, initial, final_snapshot: None, succeeded: false });
    }
    pub(crate) fn complete(&mut self, tick: u64, succeeded: bool, metrics: impl FnOnce() -> GpuLivePerformanceMetrics) {
        if let Some(m) = self.0.as_mut().and_then(|p| p.measured.as_mut()) {
            m.final_snapshot = Some(m.observer.observe(tick, metrics()));
            m.succeeded = succeeded;
        }
    }
}

fn bounded_json(value: &Value) -> io::Result<Vec<u8>> {
    struct Buf(Vec<u8>);
    impl Write for Buf {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            if b.len() > MAX_PROFILE_BYTES.saturating_sub(self.0.len()) {
                return Err(io::Error::other("optional runtime profile byte limit"));
            }
            self.0.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut buf = Buf(Vec::new());
    serde_json::to_writer(&mut buf, value).map_err(io::Error::other)?;
    Ok(buf.0)
}

impl Drop for RuntimeProfile {
    fn drop(&mut self) {
        let (Some(p), false) = (&self.0, std::thread::panicking()) else { return };
        let Some(m) = &p.measured else { return };
        let Some(fin) = &m.final_snapshot else { return };
        let report = json!({"schema":1,"kind":"continuous-runtime-profile-v1",
            "session_nonce":p.session_nonce,"organism_id":m.organism_id,"source_world_seed":m.world_seed,
            "measurement_status":if m.succeeded {"complete"} else {"error"},
            "scope":"runtime after restore/adoption through final runtime boundary; excludes owner publication and this diagnostic write",
            "initial":m.initial,"final":fin});
        let Ok(bytes) = bounded_json(&report) else { return };
        let _ = (|| -> io::Result<()> {
            let path = p.output.join(PROFILE_FILE);
            let f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
            let mut w = alife_storage::writer(&path, f)?;
            w.write_all(&bytes)?;
            w.flush()?;
            w.sync_all()
        })();
    }
}

pub(super) struct RuntimeMetrics {
    enabled_at: u64,
    prev: Option<(u64, Value)>,
}

impl RuntimeMetrics {
    pub(super) fn new(enabled_at: u64) -> Self {
        Self { enabled_at, prev: None }
    }
    pub(super) fn observe(&mut self, tick: u64, metrics: GpuLivePerformanceMetrics) -> Value {
        let Ok(snap) = serde_json::to_value(metrics) else {
            return json!({"schema":1,"delta_status":"serialization_error","cumulative":null,"delta":null});
        };
        let (mut unavail, mut delta) = (Map::new(), Map::new());
        let start_tick = self.prev.as_ref().map(|(t, _)| *t);
        let status = match &self.prev {
            None => "initial_snapshot",
            Some((bt, _)) if tick < *bt => "world_tick_regressed",
            Some((_, before)) => match (snap.as_object(), before.as_object()) {
                (Some(a), Some(b)) if a.keys().eq(b.keys()) => {
                    for (k, v) in a.iter().filter(|(k, _)| k.as_str() != PEAK) {
                        let diff = match (v.as_u64(), b[k].as_u64()) {
                            (Some(e), Some(s)) if e == u64::MAX || s == u64::MAX => Err("saturated_counter"),
                            (Some(e), Some(s)) => e.checked_sub(s).ok_or("counter_decreased_reset_or_wrap"),
                            _ => Err("non_u64_counter"),
                        };
                        match diff {
                            Ok(d) => {
                                delta.insert(k.clone(), json!(d));
                            }
                            Err(r) => {
                                delta.insert(k.clone(), Value::Null);
                                unavail.insert(k.clone(), json!(r));
                            }
                        }
                    }
                    if unavail.is_empty() {
                        "complete"
                    } else {
                        "partial"
                    }
                }
                _ => "counter_schema_changed",
            },
        };
        let valid = matches!(status, "complete" | "partial");
        let out = json!({"schema":1,"delta_status":status,"measurement_enabled_at_world_tick":self.enabled_at,
            "interval_start_world_tick":start_tick,"world_tick":tick,
            "committed_world_ticks":start_tick.and_then(|s| tick.checked_sub(s)),
            "cumulative_origin":"existing runtime-instance counters; initial snapshot is in this aggregate profile",
            "cumulative":snap,"delta":valid.then_some(delta),"delta_unavailable_fields":unavail,"delta_excludes":[PEAK],
            "time_basis":"*_wall_ns are host end-to-end wall nanoseconds (some nested inside enclosing *_wall_ns); *_task_ns are summed per-organism/per-branch task elapsed nanoseconds across workers and may exceed enclosing *_wall_ns; neither is additive GPU kernel time"});
        self.prev = Some((tick, snap));
        out
    }
}

//! Opt-in wall-clock spans for the serial training command, never live gameplay.
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    io::Write,
    path::{Path, PathBuf},
    rc::Rc,
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct CycleStageTiming(Option<Rc<RefCell<Recorder>>>);
struct Recorder {
    started: Instant,
    output: Option<PathBuf>,
    context: Value,
    active: Vec<(usize, &'static str, Option<usize>, Duration, Duration)>,
    spans: Vec<Value>,
    covered: Duration,
    next_id: usize,
}
pub(super) struct StageSpan {
    rec: Option<Rc<RefCell<Recorder>>>,
    id: usize,
}

impl CycleStageTiming {
    pub(super) fn from_environment(ctx: impl FnOnce() -> Value) -> Self {
        let on = std::env::var_os("ALIFE_FOUNDATION_PROFILE").is_some();
        Self(on.then(|| {
            Rc::new(RefCell::new(Recorder {
                started: Instant::now(),
                output: None,
                context: ctx(),
                active: Vec::new(),
                spans: Vec::new(),
                covered: Duration::ZERO,
                next_id: 0,
            }))
        }))
    }
    pub(super) fn enabled(&self) -> bool {
        self.0.is_some()
    }
    pub(super) fn own_output(&self, output: &Path) {
        if let Some(r) = &self.0 {
            r.borrow_mut().output = Some(output.to_owned());
        }
    }
    pub(super) fn annotate(&self, ctx: impl FnOnce() -> Value) {
        if let Some(r) = &self.0 {
            let mut r = r.borrow_mut();
            if let (Some(t), Value::Object(extra)) = (r.context.as_object_mut(), ctx()) {
                t.extend(extra);
            }
        }
    }
    pub(super) fn stage(&self, name: &'static str) -> StageSpan {
        let Some(rec) = &self.0 else { return StageSpan { rec: None, id: 0 } };
        let mut s = rec.borrow_mut();
        let (id, parent, start) = (s.next_id, s.active.last().map(|x| x.0), s.started.elapsed());
        s.next_id += 1;
        s.active.push((id, name, parent, start, Duration::ZERO));
        StageSpan { rec: Some(Rc::clone(rec)), id }
    }
    pub(super) fn finish(&self, err: Option<&dyn std::error::Error>) {
        let Some(r) = &self.0 else { return };
        let s = r.borrow();
        let Some(out) = &s.output else { return };
        let total = s.started.elapsed();
        let receipt = json!({"schema_version":1,"time_basis":"monotonic_host_wall_clock_around_existing_calls_not_gpu_kernel_time",
            "status":if err.is_some() {"error"} else {"complete"},"error":err.map(ToString::to_string),"context":s.context,
            "native_total_seconds":total.as_secs_f64(),"exclusive_covered_seconds":s.covered.as_secs_f64(),
            "unassigned_seconds":total.saturating_sub(s.covered).as_secs_f64(),"spans":s.spans});
        let res = serde_json::to_vec_pretty(&receipt)
            .map_err(std::io::Error::other)
            .and_then(|b| alife_storage::write(out.join("stage-timing.json"), b));
        if let Err(e) = res {
            let _ = writeln!(std::io::stderr(), "could not write optional cycle stage timing: {e}");
        }
    }
}

impl StageSpan {
    pub(super) fn finish(mut self) {
        self.close("complete");
    }
    fn close(&mut self, status: &'static str) {
        let Some(rec) = self.rec.take() else { return };
        let mut s = rec.borrow_mut();
        let Some((id, name, parent, start, children)) = s.active.pop() else { return };
        debug_assert_eq!(id, self.id, "cycle spans must close in stack order");
        let elapsed = s.started.elapsed().saturating_sub(start);
        let exclusive = elapsed.saturating_sub(children);
        s.covered += exclusive;
        if let Some(p) = s.active.last_mut() {
            p.4 += elapsed;
        }
        s.spans.push(json!({"id":id,"name":name,"parent_id":parent,"call_count":1,"status":status,
            "elapsed_seconds":elapsed.as_secs_f64(),"exclusive_seconds":exclusive.as_secs_f64()}));
    }
}
impl Drop for StageSpan {
    fn drop(&mut self) {
        self.close("interrupted");
    }
}

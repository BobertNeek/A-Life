//! Opt-in wall-clock spans for the serial training command, never live gameplay.
//! This diagnostic sidecar is deliberately outside canonical training identities.

use std::{
    cell::RefCell,
    io::Write,
    path::Path,
    rc::Rc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};

#[derive(Default)]
pub(super) struct CycleStageTiming(Option<Rc<RefCell<Recorder>>>);

struct Recorder {
    clock: Box<dyn Fn() -> Duration>,
    output: Option<std::path::PathBuf>,
    context: Value,
    active: Vec<ActiveSpan>,
    spans: Vec<Value>,
    covered: Duration,
    next_id: usize,
}

struct ActiveSpan {
    id: usize,
    name: &'static str,
    parent: Option<usize>,
    start: Duration,
    children: Duration,
}

pub(super) struct StageSpan {
    recorder: Option<Rc<RefCell<Recorder>>>,
    id: usize,
}

impl CycleStageTiming {
    pub(super) fn from_environment(context: impl FnOnce() -> Value) -> Self {
        if std::env::var_os("ALIFE_FOUNDATION_PROFILE").is_none() {
            return Self::default();
        }
        let start = Instant::now();
        Self::with_clock(Box::new(move || start.elapsed()), context())
    }

    fn with_clock(clock: Box<dyn Fn() -> Duration>, context: Value) -> Self {
        Self(Some(Rc::new(RefCell::new(Recorder {
            clock,
            output: None,
            context,
            active: Vec::new(),
            spans: Vec::new(),
            covered: Duration::ZERO,
            next_id: 0,
        }))))
    }

    pub(super) fn enabled(&self) -> bool {
        self.0.is_some()
    }

    // Call only inside in_new_directory's operation, after its atomic claim.
    pub(super) fn own_output(&self, output: &Path) {
        if let Some(recorder) = &self.0 {
            recorder.borrow_mut().output = Some(output.to_owned());
        }
    }

    pub(super) fn annotate(&self, context: impl FnOnce() -> Value) {
        if let Some(recorder) = &self.0 {
            let mut recorder = recorder.borrow_mut();
            if let (Some(target), Value::Object(extra)) =
                (recorder.context.as_object_mut(), context())
            {
                target.extend(extra);
            }
        }
    }

    pub(super) fn stage(&self, name: &'static str) -> StageSpan {
        let Some(recorder) = &self.0 else {
            return StageSpan {
                recorder: None,
                id: 0,
            };
        };
        let mut state = recorder.borrow_mut();
        let id = state.next_id;
        state.next_id += 1;
        let parent = state.active.last().map(|span| span.id);
        let start = (state.clock)();
        state.active.push(ActiveSpan {
            id,
            name,
            parent,
            start,
            children: Duration::ZERO,
        });
        StageSpan {
            recorder: Some(Rc::clone(recorder)),
            id,
        }
    }

    fn receipt(&self, error: Option<&dyn std::error::Error>) -> Option<Value> {
        let recorder = self.0.as_ref()?.borrow();
        let total = (recorder.clock)();
        Some(json!({
            "schema_version": 1,
            "time_basis": "monotonic_host_wall_clock_around_existing_calls_not_gpu_kernel_time",
            "status": if error.is_some() { "error" } else { "complete" },
            "error": error.map(ToString::to_string),
            "context": recorder.context,
            "native_total_seconds": total.as_secs_f64(),
            "exclusive_covered_seconds": recorder.covered.as_secs_f64(),
            "unassigned_seconds": total.saturating_sub(recorder.covered).as_secs_f64(),
            "spans": recorder.spans,
        }))
    }

    pub(super) fn finish(&self, error: Option<&dyn std::error::Error>) {
        let Some(receipt) = self.receipt(error) else {
            return;
        };
        let output = self
            .0
            .as_ref()
            .and_then(|state| state.borrow().output.clone());
        // Admission failures have no owned destination. Never create or overwrite
        // a source/foreign directory just to persist profiling diagnostics.
        let Some(output) = output else {
            return;
        };
        let result = serde_json::to_vec_pretty(&receipt)
            .map_err(std::io::Error::other)
            .and_then(|bytes| alife_storage::write(output.join("stage-timing.json"), bytes));
        if let Err(error) = result {
            // Profiling failure must not replace a training error, or turn a
            // successfully sealed cycle into a failed cycle.
            let _ = writeln!(
                std::io::stderr(),
                "could not write optional cycle stage timing: {error}"
            );
        }
    }
}

impl StageSpan {
    pub(super) fn finish(mut self) {
        self.close("complete");
    }

    fn close(&mut self, status: &'static str) {
        let Some(recorder) = self.recorder.take() else {
            return;
        };
        let mut state = recorder.borrow_mut();
        let Some(span) = state.active.pop() else {
            return;
        };
        debug_assert_eq!(span.id, self.id, "cycle spans must close in stack order");
        let elapsed = (state.clock)().saturating_sub(span.start);
        let exclusive = elapsed.saturating_sub(span.children);
        state.covered += exclusive;
        if let Some(parent) = state.active.last_mut() {
            parent.children += elapsed;
        }
        state.spans.push(json!({
            "id": span.id,
            "name": span.name,
            "parent_id": span.parent,
            "call_count": 1,
            "status": status,
            "elapsed_seconds": elapsed.as_secs_f64(),
            "exclusive_seconds": exclusive.as_secs_f64(),
        }));
    }
}

impl Drop for StageSpan {
    fn drop(&mut self) {
        // A normal ?/early return closes the active span without consuming or
        // transforming the original error. Aborted processes cannot flush.
        self.close("interrupted");
    }
}

//! Stage timing covering setup, captures, updates, and resource release.
use super::Result;
use std::{
    cell::RefCell,
    path::Path,
    rc::Rc,
    time::{Duration, Instant},
};

#[derive(Clone)]
pub(super) struct RunTiming {
    started: Instant,
    clock: Rc<dyn Fn() -> Duration>,
    state: Rc<RefCell<State>>,
    collection_limit: Duration,
    total_limit: Option<Duration>,
}

#[derive(Default, serde::Serialize)]
struct State {
    #[serde(skip)]
    output: Option<std::path::PathBuf>,
    schema: &'static str,
    collection_allowance_seconds: u64,
    qualification_allowance_seconds: Option<u64>,
    status: &'static str,
    elapsed_seconds: f64,
    error: Option<String>,
    training_decisions: usize,
    holdout_decisions: usize,
    stages: Vec<Stage>,
    #[serde(skip)]
    active: Vec<usize>,
}

#[derive(serde::Serialize)]
struct Stage {
    name: String,
    parent: Option<usize>,
    started_seconds: f64,
    /// Null while running; an unfinished stage is never a measured zero.
    elapsed_seconds: Option<f64>,
    status: &'static str,
    error: Option<String>,
}

impl RunTiming {
    pub fn new(collection_seconds: u64, total_seconds: Option<u64>) -> Self {
        let started = Instant::now();
        Self {
            started,
            clock: Rc::new(move || started.elapsed()),
            state: Rc::new(RefCell::new(State {
                status: "running",
                schema: "alife.simulator-rehearsal-timing.v1",
                collection_allowance_seconds: collection_seconds,
                qualification_allowance_seconds: total_seconds,
                ..State::default()
            })),
            collection_limit: Duration::from_secs(collection_seconds),
            total_limit: total_seconds.map(Duration::from_secs),
        }
    }

    pub fn elapsed(&self) -> Duration {
        (self.clock)()
    }

    pub fn collection_expired(&self) -> bool {
        self.elapsed() >= self.collection_limit
    }

    pub fn collection_deadline(&self) -> Instant {
        self.started
            + self
                .collection_limit
                .min(self.total_limit.unwrap_or(self.collection_limit))
    }

    pub fn deadline(&self, fallback: Instant) -> Instant {
        self.total_limit
            .map_or(fallback, |limit| fallback.min(self.started + limit))
    }

    pub fn check(&self) -> Result<()> {
        if self
            .total_limit
            .is_some_and(|limit| self.elapsed() >= limit)
        {
            return Err("whole-process qualification allowance expired".into());
        }
        Ok(())
    }

    /// Called only after this invocation atomically claimed a new directory.
    pub fn own_output(&self, output: &Path) -> Result<()> {
        self.state.borrow_mut().output = Some(output.to_path_buf());
        self.persist()
    }

    pub fn record_decisions(&self, count: usize, holdout: bool) -> Result<()> {
        let mut state = self.state.borrow_mut();
        if holdout {
            state.holdout_decisions += count;
        } else {
            state.training_decisions += count;
        }
        drop(state);
        self.persist()
    }

    fn persist(&self) -> Result<()> {
        use std::io::Write;
        let mut state = self.state.borrow_mut();
        state.elapsed_seconds = self.elapsed().as_secs_f64();
        if let Some(output) = &state.output {
            // The journal is the interruption-safe history: if a process is
            // stopped during a write, readers use its last complete JSON line.
            // Sync before replacing the convenient summary. Never keep a file
            // handle across stages (including Windows owner release).
            let mut event = serde_json::to_vec(&*state)?;
            event.push(b'\n');
            let mut journal = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(output.join("stage-timing.jsonl"))?;
            journal.write_all(&event)?;
            journal.sync_data()?;
            drop(journal);
            std::fs::write(
                output.join("stage-timing.json"),
                serde_json::to_vec_pretty(&*state)?,
            )?;
        }
        Ok(())
    }

    pub fn stage<T>(&self, name: impl Into<String>, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let name = name.into();
        let start = self.elapsed();
        if let Err(error) = self.check() {
            let mut state = self.state.borrow_mut();
            let parent = state.active.last().copied();
            state.stages.push(Stage {
                name,
                parent,
                started_seconds: start.as_secs_f64(),
                elapsed_seconds: None,
                status: "not_admitted",
                error: Some(error.to_string()),
            });
            drop(state);
            self.persist()?;
            return Err(error);
        }
        let id = {
            let mut state = self.state.borrow_mut();
            let id = state.stages.len();
            let parent = state.active.last().copied();
            state.stages.push(Stage {
                name,
                parent,
                started_seconds: start.as_secs_f64(),
                elapsed_seconds: None,
                status: "running",
                error: None,
            });
            state.active.push(id);
            id
        };
        // A failed diagnostic write must unwind the active stack too; it must
        // never admit unrecorded work or turn its parent's exit into a panic.
        let result = self.persist().and_then(|()| work()).and_then(|value| {
            self.check()?;
            Ok(value)
        });
        {
            let mut state = self.state.borrow_mut();
            assert_eq!(state.active.pop(), Some(id));
            let stage = &mut state.stages[id];
            stage.elapsed_seconds = Some(self.elapsed().saturating_sub(start).as_secs_f64());
            stage.status = if result.is_ok() {
                "completed"
            } else {
                "failed"
            };
            stage.error = result.as_ref().err().map(ToString::to_string);
        }
        self.persist()?;
        result
    }

    /// Includes final publication and its checks. A failed bounded run can
    /// retain diagnostics/checkpoint bytes, but never an admissible marker.
    pub fn finish<T>(&self, result: Result<T>) -> Result<T> {
        let result = result.and_then(|value| {
            self.check()?;
            Ok(value)
        });
        {
            let mut state = self.state.borrow_mut();
            state.status = if result.is_ok() {
                "completed"
            } else {
                "failed"
            };
            state.error = result.as_ref().err().map(ToString::to_string);
        }
        let result = self.persist().and(result).and_then(|value| {
            self.check()?;
            Ok(value)
        });
        if let Err(error) = &result {
            let output = self.state.borrow().output.clone();
            if let Some(output) = output {
                let marker = output.join("rehearsal-continuation.json");
                match std::fs::remove_file(marker) {
                    Ok(()) => (),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                    Err(e) => {
                        return Err(format!("{error}; completion-marker removal failed: {e}").into())
                    }
                }
            }
            let mut state = self.state.borrow_mut();
            state.status = "failed";
            state.error = Some(error.to_string());
            drop(state);
            self.persist()?;
        }
        result
    }
}

pub(super) fn optional_stage<T>(
    timing: Option<&RunTiming>,
    name: &str,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    match timing {
        Some(timing) => timing.stage(name, work),
        None => work(),
    }
}

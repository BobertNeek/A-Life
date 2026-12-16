//! Ordered, bounded replay preparation beside the live collector.
use super::*;
use std::{
    any::Any,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{mpsc, Arc, Mutex},
    thread::{self, JoinHandle},
};

const QUEUED_CAPTURES: usize = 1;
const MAX_CAPTURE_ARRAY_BYTES: u64 = 8 * 1024 * 1024;
const CONCURRENT_REPLAY_HEADROOM: u64 = 64 * 1024 * 1024;

type WRes<T> = std::result::Result<T, String>;

trait ReplayWindow: Send + 'static {
    type Capture: Send + 'static;
    type Finished: Send + 'static;
    fn append(&mut self, capture: Self::Capture) -> WRes<()>;
    fn seal(self) -> WRes<Self::Finished>;
}

fn replay_panic(op: &str, p: Box<dyn Any + Send>) -> String {
    let msg = p
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| p.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload");
    format!("replay {op} panicked: {msg}")
}
fn catch_op<T>(op: &str, f: impl FnOnce() -> WRes<T>) -> WRes<T> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| Err(replay_panic(op, p)))
}
fn op_err(op: &str, pol: u64, row: u64, tick: Option<u64>, e: impl std::fmt::Display) -> String {
    let t = tick.map_or_else(|| "none".to_owned(), |t| t.to_string());
    format!("replay {op} failed (policy={pol}, next_row={row}, tick={t}): {e}")
}

enum Command<W: ReplayWindow> {
    Start(W),
    Append(W::Capture),
    Finish(mpsc::SyncSender<WRes<W::Finished>>),
    Discard(mpsc::SyncSender<WRes<()>>),
    Shutdown,
}

struct OrderedReplayWorker<W: ReplayWindow> {
    cmds: mpsc::SyncSender<Command<W>>,
    failure: Arc<Mutex<Option<String>>>,
    thread: Option<JoinHandle<()>>,
    active: bool,
}

impl<W: ReplayWindow> OrderedReplayWorker<W> {
    fn new() -> Result<Self> {
        let (cmds, rx) = mpsc::sync_channel(QUEUED_CAPTURES);
        let failure = Arc::new(Mutex::new(None));
        let obs_fail = failure.clone();
        let thread = thread::Builder::new().name("alife-replay-writer".into()).spawn(move || {
            let (mut win, mut err): (Option<W>, Option<String>) = (None, None);
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    Command::Start(next) => (win, err) = (Some(next), None),
                    Command::Append(cap) if err.is_none() => {
                        let out = catch_op("writer", || {
                            win.as_mut().ok_or_else(|| "replay worker has no active cohort".to_owned())?.append(cap)
                        });
                        if let Err(e) = out {
                            if let Ok(mut g) = obs_fail.lock() {
                                *g = Some(e.clone());
                            }
                            err = Some(e);
                        }
                    }
                    Command::Append(_) => {}
                    Command::Finish(tx) => {
                        let res = match (err.take(), win.take()) {
                            (Some(e), _) => Err(e),
                            (None, Some(w)) => catch_op("seal", || w.seal()),
                            (None, None) => Err("replay worker has no active cohort".into()),
                        };
                        let _ = tx.send(res);
                    }
                    Command::Discard(tx) => {
                        drop(win.take());
                        let _ = tx.send(err.take().map_or(Ok(()), Err));
                    }
                    Command::Shutdown => break,
                }
            }
            drop(win);
        })?;
        Ok(Self { cmds, failure, thread: Some(thread), active: false })
    }

    fn start(&mut self, win: W) -> Result<()> {
        chk(!self.active, "replay worker already has an active cohort")?;
        *self.failure.lock().map_err(|_| "replay worker failure lock poisoned")? = None;
        self.cmds.send(Command::Start(win)).map_err(|_| "replay worker stopped before cohort start")?;
        self.active = true;
        Ok(())
    }

    fn check(&self) -> Result<()> {
        if let Some(e) = self.failure.lock().map_err(|_| "replay worker failure lock poisoned")?.as_ref() {
            return Err(format!("background replay preparation failed: {e}").into());
        }
        chk(!self.thread.as_ref().is_none_or(JoinHandle::is_finished), "replay worker stopped unexpectedly")
    }

    fn append(&mut self, cap: W::Capture) -> Result<()> {
        chk(self.active, "replay worker has no active cohort")?;
        self.check()?;
        self.cmds.send(Command::Append(cap)).map_err(|_| "replay worker stopped before capture enqueue")?;
        self.check()
    }

    fn rpc<R>(&mut self, stage: &str, make: impl FnOnce(mpsc::SyncSender<WRes<R>>) -> Command<W>) -> Result<R> {
        chk(self.active, "replay worker has no active cohort")?;
        let (tx, rx) = mpsc::sync_channel(1);
        self.cmds.send(make(tx)).map_err(|_| format!("replay worker stopped before cohort {stage}"))?;
        self.active = false;
        rx.recv().map_err(|_| format!("replay worker stopped during cohort {stage}"))?.map_err(Into::into)
    }
}

impl<W: ReplayWindow> Drop for OrderedReplayWorker<W> {
    fn drop(&mut self) {
        let _ = self.cmds.send(Command::Shutdown);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Capture {
    step: Step,
    new_segment: bool,
}

struct CapturedReplayWindow {
    writer: FoundationReplayWriter,
    cohort: CohortReplayWriter,
    refs: Vec<RecRef>,
}

pub(crate) struct FinishedReplayWindow {
    pub references: Vec<RecRef>,
    pub commit: FoundationCohortReplayCommit,
}

impl ReplayWindow for CapturedReplayWindow {
    type Capture = Capture;
    type Finished = FinishedReplayWindow;

    fn append(&mut self, cap: Capture) -> WRes<()> {
        let (pol, row, tk) =
            (self.writer.source.policy_version, self.writer.next_index, Some(cap.step.frame.tick().raw()));
        if cap.new_segment {
            self.writer.start_segment().map_err(|e| op_err("start segment", pol, row, tk, e))?;
        }
        let rf =
            self.writer.append_cohort(&cap.step, &mut self.cohort).map_err(|e| op_err("append", pol, row, tk, e))?;
        self.refs.push(rf);
        Ok(())
    }

    fn seal(self) -> WRes<FinishedReplayWindow> {
        let (pol, row, tk) =
            (self.writer.source.policy_version, self.writer.next_index, self.refs.last().map(|r| r.tick));
        let commit = self.cohort.seal().map_err(|e| op_err("seal", pol, row, tk, e))?;
        Ok(FinishedReplayWindow { references: self.refs, commit })
    }
}

pub(crate) struct FoundationReplayWorker {
    worker: OrderedReplayWorker<CapturedReplayWindow>,
    budget: Option<Budget>,
}

impl FoundationReplayWorker {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self { worker: OrderedReplayWorker::new()?, budget: None })
    }
    pub(crate) fn start(&mut self, writer: FoundationReplayWriter, cohort: CohortReplayWriter) -> Result<()> {
        writer.budget.check_additional(CONCURRENT_REPLAY_HEADROOM)?;
        let b = writer.budget;
        self.worker.start(CapturedReplayWindow { writer, cohort, refs: Vec::new() })?;
        self.budget = Some(b);
        Ok(())
    }
    pub(crate) fn check(&self) -> Result<()> {
        self.worker.check()?;
        self.budget.ok_or("replay worker has no active cohort")?.check_additional(CONCURRENT_REPLAY_HEADROOM)
    }
    pub(crate) fn append(&mut self, step: Step, new_segment: bool) -> Result<()> {
        let bytes = (step.before.mutable_words.len() as u64)
            .checked_add(step.after_inference.mutable_words.len() as u64)
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(invalid)?;
        chk(bytes <= MAX_CAPTURE_ARRAY_BYTES, "continuous replay capture exceeds bounded worker array capacity")?;
        self.check()?;
        self.worker.append(Capture { step, new_segment })
    }
    pub(crate) fn finish(&mut self) -> Result<FinishedReplayWindow> {
        let r = self.worker.rpc("finish", Command::Finish);
        self.budget = None;
        r
    }
    pub(crate) fn discard(&mut self) -> Result<()> {
        let r = self.worker.rpc("discard", Command::Discard);
        self.budget = None;
        r
    }
}

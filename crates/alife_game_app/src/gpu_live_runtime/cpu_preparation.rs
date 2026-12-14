//! Immutable per-owner CPU preparation with deterministic ordered collection.
use super::*;
use alife_gpu_backend::{GpuBrainSlot, GpuClosedLoopError};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub(super) struct CapturedCpuPreparation {
    pub forecast_enabled: bool,
    pub lookahead_enabled: bool,
    pub alias_evidence: BTreeMap<alife_core::TrackedObjectId, NormalizedScalar>,
    pub approximate_cache:
        Option<std::sync::Arc<super::approximate_cognition::ApproximateCognitionCache>>,
    pub draft: PerceptionFrameDraft,
    pub candidate_binding: Option<alife_world::GroundedCandidateBinding>,
    pub sequence_id: ExperienceSequenceId,
    pub homeostasis: HomeostaticSnapshot,
    pub hysteresis: alife_core::HysteresisState,
    pub policy: AttentionSelectionPolicy,
    pub neural_receptors: NeuralReceptorFrame,
    pub receptor_effects: NeuralReceptorEffects,
}

pub(super) struct CapturedLivePreparation {
    pub handle: GpuBrainHandle,
    pub world_entity_id: WorldEntityId,
    pub input: CapturedCpuPreparation,
}

pub(super) struct CpuPreparationJob<'a> {
    pub input: &'a CapturedCpuPreparation,
    pub slot: Option<&'a GpuBrainSlot>,
    pub memory: Option<&'a MemorySidecarState>,
    pub topology: Option<&'a TopologySidecar>,
    pub predictor: Option<&'a GroundedSuccessorPredictor>,
}

#[derive(Debug, PartialEq)]
pub(super) struct PreparedCpuFrame {
    pub frame: PerceptionFrame,
    pub memory_recall: FinalizedMemoryRecall,
    pub memory_upload: GpuMemoryContextUpload,
}

pub(super) use alife_runtime::canonical_preparation::CanonicalPreparationTiming as CpuPreparationTiming;

pub(super) struct CpuPreparationOutcome {
    pub approximate_cache:
        Option<std::sync::Arc<super::approximate_cognition::ApproximateCognitionCache>>,
    pub result: Result<PreparedCpuFrame, ScaffoldContractError>,
    pub stage: &'static str,
    pub hysteresis: Option<alife_core::HysteresisState>,
    pub timing: CpuPreparationTiming,
}

// Hints are captured serially into each owned draft before a worker sees it.
// No worker may request, poll or consume a hint, including serial spawn fallback.
pub(super) fn preparation_worker_count(rows: usize, available: usize) -> usize {
    let budget = if rows >= 32 {
        4
    } else if rows >= 8 {
        2
    } else {
        1
    };
    available.clamp(1, budget)
}

pub(super) fn upload_error(error: GpuClosedLoopError) -> ScaffoldContractError {
    match error {
        GpuClosedLoopError::LayoutMismatch => ScaffoldContractError::GpuLayoutMismatch,
        GpuClosedLoopError::StaleOrForeignHandle => ScaffoldContractError::BrainOwnershipMismatch,
        GpuClosedLoopError::MalformedUpload
        | GpuClosedLoopError::NonFinitePayload
        | GpuClosedLoopError::InvalidOffsetDomain => ScaffoldContractError::InvalidPerceptionFrame,
        GpuClosedLoopError::CapacityExceeded
        | GpuClosedLoopError::ArithmeticOverflow
        | GpuClosedLoopError::SubmissionFailed => ScaffoldContractError::NeuralBackendUnavailable,
    }
}

// select_focal_targets copies identities and salience from the same selected
// indices, including hysteresis reordering. Tracked novelty was computed from
// this job's immutable memory bank before selection; reuse those exact bits.
fn prepare_cpu_row(job: &CpuPreparationJob<'_>, measure: bool) -> CpuPreparationOutcome {
    if job.input.approximate_cache.is_some() {
        return super::approximate_cognition::prepare_row(job, measure);
    }
    let input = job.input;
    let shared = alife_runtime::canonical_preparation::CanonicalPreparationInput {
        lookahead_enabled: input.lookahead_enabled,
        alias_evidence: input.alias_evidence.clone(),
        draft: input.draft.clone(),
        candidate_binding: input.candidate_binding.clone(),
        sequence_id: input.sequence_id,
        homeostasis: input.homeostasis,
        hysteresis: input.hysteresis,
        policy: input.policy,
        neural_receptors: input.neural_receptors.clone(),
        receptor_effects: input.receptor_effects,
    };
    let Some(memory) = job.memory else {
        return CpuPreparationOutcome {
            approximate_cache: None,
            result: Err(ScaffoldContractError::BrainOwnershipMismatch),
            stage: "baseline recall",
            hysteresis: None,
            timing: Default::default(),
        };
    };
    let Some(topology) = job.topology else {
        return CpuPreparationOutcome {
            approximate_cache: None,
            result: Err(ScaffoldContractError::BrainOwnershipMismatch),
            stage: "baseline recall",
            hysteresis: None,
            timing: Default::default(),
        };
    };
    let Some(predictor) = job.predictor else {
        return CpuPreparationOutcome {
            approximate_cache: None,
            result: Err(ScaffoldContractError::BrainOwnershipMismatch),
            stage: "baseline recall",
            hysteresis: None,
            timing: Default::default(),
        };
    };
    let outcome = alife_runtime::canonical_preparation::prepare_canonical_game_frame(
        &shared, memory, topology, predictor, measure,
    );
    let mut timing = outcome.timing;
    let mut stage = outcome.stage;
    let result = outcome.result.and_then(|prepared| {
        let frame = prepared.frame;
        let memory_recall = prepared.memory_recall;
        let started = measure.then(Instant::now);
        stage = "GPU memory upload";
        let slot = job
            .slot
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        // The backend packs the payload; preparation needs only its binding.
        let record = slot.record();
        let binding = alife_gpu_backend::GpuPerceptionFrameBinding {
            perception_header_index: 0,
            slot: record.slot,
            slot_generation: record.slot_generation,
            tick: frame.tick(),
            candidate_count: frame.candidates().len() as u16,
            base_frame_digest: frame.base_digest(),
            context_digest: frame.context().canonical_digest(),
            final_frame_digest: frame.frame_digest(),
        };
        let memory_upload = GpuMemoryContextUpload::try_from_finalized_runtime(
            &frame,
            &memory_recall,
            binding,
            slot,
            input.forecast_enabled,
        )
        .map_err(upload_error)?
        .bind_neural_receptor_effects(input.receptor_effects)
        .map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)?;
        timing.gpu_upload_wall_ns = timing
            .gpu_upload_wall_ns
            .saturating_add(started.map_or(0, elapsed_ns));
        Ok(PreparedCpuFrame {
            frame,
            memory_recall,
            memory_upload,
        })
    });
    CpuPreparationOutcome {
        approximate_cache: None,
        result,
        stage,
        hysteresis: outcome.hysteresis,
        timing,
    }
}

// Faults exist only in CPU tests, without environment switches or live hooks.
#[cfg(test)]
#[derive(Default)]
struct PreparationFaults {
    spawn_failure: bool,
    panic_row: Option<usize>,
    visits: Vec<std::sync::atomic::AtomicUsize>,
}

pub(super) fn prepare_cpu_rows(
    jobs: &[CpuPreparationJob<'_>],
    workers: usize,
    measure: bool,
) -> Result<Vec<CpuPreparationOutcome>, ScaffoldContractError> {
    prepare_cpu_rows_inner(
        jobs,
        workers,
        measure,
        #[cfg(test)]
        &PreparationFaults::default(),
    )
}

struct PoolTask {
    run: unsafe fn(*const ()),
    data: *const (),
}

// SAFETY: `PoolTask` carries a typed pointer to a stack-resident `ChunkSlot`
// whose referenced `jobs` slice and `compute` closure are `Sync`, and whose
// exclusive output cell is only accessed by the single worker that receives
// this task before `done_tx` signals completion.
unsafe impl Send for PoolTask {}

struct PoolWorker {
    tx: std::sync::mpsc::SyncSender<PoolTask>,
    done_rx: std::sync::mpsc::Receiver<bool>,
}

const MAX_PERSISTENT_WORKERS: usize = 7;

fn persistent_pool() -> &'static std::sync::Mutex<Vec<PoolWorker>> {
    static POOL: std::sync::OnceLock<std::sync::Mutex<Vec<PoolWorker>>> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let mut workers = Vec::with_capacity(MAX_PERSISTENT_WORKERS);
        for _ in 0..MAX_PERSISTENT_WORKERS {
            let (tx, rx) = std::sync::mpsc::sync_channel::<PoolTask>(1);
            let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<bool>(1);
            let spawned = thread::Builder::new()
                .name("alife-cpu-preparation".into())
                .spawn(move || {
                    while let Ok(task) = rx.recv() {
                        let panicked = catch_unwind(AssertUnwindSafe(|| {
                            // SAFETY: The caller holds the pool mutex and waits
                            // on `done_rx` (including on unwind via `JoinGuard`)
                            // before dropping `task.data`.
                            unsafe { (task.run)(task.data) };
                        }))
                        .is_err();
                        if done_tx.send(panicked).is_err() {
                            break;
                        }
                    }
                });
            if spawned.is_ok() {
                workers.push(PoolWorker { tx, done_rx });
            }
        }
        std::sync::Mutex::new(workers)
    })
}

struct ChunkSlot<'a, F> {
    compute: &'a F,
    chunk: &'a [CpuPreparationJob<'a>],
    offset: usize,
    output: std::cell::UnsafeCell<Option<Vec<CpuPreparationOutcome>>>,
}

unsafe fn run_chunk_slot<F>(ptr: *const ())
where
    F: Fn(&[CpuPreparationJob<'_>], usize) -> Vec<CpuPreparationOutcome> + Sync,
{
    let slot = unsafe { &*(ptr as *const ChunkSlot<'_, F>) };
    let rows = (slot.compute)(slot.chunk, slot.offset);
    unsafe {
        *slot.output.get() = Some(rows);
    }
}

fn make_pool_task<F>(slot: &ChunkSlot<'_, F>) -> PoolTask
where
    F: Fn(&[CpuPreparationJob<'_>], usize) -> Vec<CpuPreparationOutcome> + Sync,
{
    PoolTask {
        run: run_chunk_slot::<F>,
        data: (slot as *const ChunkSlot<'_, F>).cast(),
    }
}

struct MutSliceSlot<'a, T, F> {
    func: &'a F,
    slice: std::cell::UnsafeCell<&'a mut [T]>,
}

unsafe fn run_mut_slice_slot<T, F>(ptr: *const ())
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    let slot = unsafe { &*(ptr as *const MutSliceSlot<'_, T, F>) };
    let slice = unsafe { &mut *slot.slice.get() };
    for item in slice.iter_mut() {
        (slot.func)(item);
    }
}

fn make_mut_slice_task<T, F>(slot: &MutSliceSlot<'_, T, F>) -> PoolTask
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    PoolTask {
        run: run_mut_slice_slot::<T, F>,
        data: (slot as *const MutSliceSlot<'_, T, F>).cast(),
    }
}

/// Runs `func` over disjoint chunks of `items` using the persistent CPU worker
/// pool, guaranteeing deterministic in-place mutation of every element.
pub(super) fn run_parallel_mut<T, F>(items: &mut [T], workers: usize, func: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    if workers < 2 || items.len() < 4 {
        for item in items {
            func(item);
        }
        return;
    }
    let grain = items.len().div_ceil(workers);
    let mut chunks = items.chunks_mut(grain);
    let Some(first) = chunks.next() else {
        return;
    };
    let pool_guard = persistent_pool()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut slots: Vec<MutSliceSlot<'_, T, F>> = chunks
        .map(|chunk| MutSliceSlot {
            func: &func,
            slice: std::cell::UnsafeCell::new(chunk),
        })
        .collect();
    let dispatch_count = slots.len().min(pool_guard.len());
    let mut join_guard = PoolJoinGuard {
        workers: &pool_guard,
        dispatched: 0,
        joined: 0,
        any_panicked: false,
    };
    for i in 0..dispatch_count {
        let task = make_mut_slice_task(&slots[i]);
        if pool_guard[i].tx.send(task).is_ok() {
            join_guard.dispatched += 1;
        } else {
            break;
        }
    }
    let dispatched = join_guard.dispatched;
    for item in first {
        func(item);
    }
    for slot in &mut slots[dispatched..] {
        for item in slot.slice.get_mut().iter_mut() {
            func(item);
        }
    }
    join_guard.join_all();
    drop(join_guard);
}

struct PoolJoinGuard<'a> {
    workers: &'a [PoolWorker],
    dispatched: usize,
    joined: usize,
    any_panicked: bool,
}

impl PoolJoinGuard<'_> {
    fn join_all(&mut self) {
        while self.joined < self.dispatched {
            match self.workers[self.joined].done_rx.recv() {
                Ok(false) => {}
                Ok(true) | Err(_) => self.any_panicked = true,
            }
            self.joined += 1;
        }
    }
}

impl Drop for PoolJoinGuard<'_> {
    fn drop(&mut self) {
        self.join_all();
    }
}

fn prepare_cpu_rows_inner(
    jobs: &[CpuPreparationJob<'_>],
    workers: usize,
    measure: bool,
    #[cfg(test)] faults: &PreparationFaults,
) -> Result<Vec<CpuPreparationOutcome>, ScaffoldContractError> {
    let compute = |rows: &[CpuPreparationJob<'_>], offset: usize| {
        rows.iter()
            .enumerate()
            .map(|(index, row)| {
                #[cfg(test)]
                {
                    if let Some(visits) = faults.visits.get(offset + index) {
                        visits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    assert_ne!(
                        faults.panic_row,
                        Some(offset + index),
                        "injected CPU preparation panic"
                    );
                }
                #[cfg(not(test))]
                let _ = (index, offset);
                prepare_cpu_row(row, measure)
            })
            .collect::<Vec<_>>()
    };
    // Both halves borrow retained inputs. A failed spawn drops no captured
    // draft/hint; fallback computes each row once and never repeats housekeeping.
    catch_unwind(AssertUnwindSafe(|| {
        if workers < 2 || jobs.len() < 2 {
            return Ok(compute(jobs, 0));
        }
        #[cfg(test)]
        let forced_spawn_failure = faults.spawn_failure;
        #[cfg(not(test))]
        let forced_spawn_failure = false;
        if forced_spawn_failure {
            return Ok(compute(jobs, 0));
        }
        let grain = jobs.len().div_ceil(workers);
        let mut chunks = jobs.chunks(grain);
        let first = chunks.next().expect("nonempty jobs");
        let pool_guard = persistent_pool()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut slots: Vec<ChunkSlot<'_, _>> = chunks
            .enumerate()
            .map(|(i, chunk)| ChunkSlot {
                compute: &compute,
                chunk,
                offset: (i + 1) * grain,
                output: std::cell::UnsafeCell::new(None),
            })
            .collect();
        let dispatch_count = slots.len().min(pool_guard.len());
        let mut join_guard = PoolJoinGuard {
            workers: &pool_guard,
            dispatched: 0,
            joined: 0,
            any_panicked: false,
        };
        for i in 0..dispatch_count {
            let task = make_pool_task(&slots[i]);
            if pool_guard[i].tx.send(task).is_ok() {
                join_guard.dispatched += 1;
            } else {
                break;
            }
        }
        let dispatched = join_guard.dispatched;
        let output = catch_unwind(AssertUnwindSafe(|| compute(first, 0)));
        // Run any remaining chunks if fewer pool workers were available.
        let mut fallback_failed = false;
        for slot in &mut slots[dispatched..] {
            match catch_unwind(AssertUnwindSafe(|| compute(slot.chunk, slot.offset))) {
                Ok(rows) => *slot.output.get_mut() = Some(rows),
                Err(_) => fallback_failed = true,
            }
        }
        // Join all dispatched workers before reading `slots` or returning.
        join_guard.join_all();
        let child_failed = join_guard.any_panicked || fallback_failed;
        drop(join_guard);
        if child_failed {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        let mut output = output.map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)?;
        for slot in &mut slots {
            let rows = slot
                .output
                .get_mut()
                .take()
                .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
            output.extend(rows);
        }
        Ok(output)
    }))
    .map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)?
}

#[cfg(test)]
#[path = "cpu_preparation_tests.rs"]
mod tests;

//! Immutable per-owner CPU preparation with deterministic ordered collection.
use super::*;
use alife_gpu_backend::{GpuBrainSlot, GpuClosedLoopError};
use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub(super) struct CapturedCpuPreparation {
    pub forecast_enabled: bool,
    pub canonical: CanonicalPreparationInput,
    pub approximate_cache: Option<std::sync::Arc<super::approximate_cognition::ApproximateCognitionCache>>,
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
    pub approximate_cache: Option<std::sync::Arc<super::approximate_cognition::ApproximateCognitionCache>>,
    pub result: Result<PreparedCpuFrame, ScaffoldContractError>,
    pub stage: &'static str,
    pub hysteresis: Option<alife_core::HysteresisState>,
    pub timing: CpuPreparationTiming,
}

pub(super) fn preparation_worker_count(rows: usize, available: usize) -> usize {
    if rows < 4 || available < 2 {
        return 1;
    }
    // Keep one hardware thread free for the renderer/UI thread while saturating
    // the remaining cores on medium and large populations.
    let cap = if cfg!(feature = "hot-weight-workbench") {
        available.clamp(1, 8)
    } else {
        available.saturating_sub(1).clamp(1, 7)
    };
    if rows >= 16 {
        cap
    } else {
        cap.min(4)
    }
}

fn upload_error(error: GpuClosedLoopError) -> ScaffoldContractError {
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

impl CpuPreparationJob<'_> {
    pub(super) fn upload(
        &self,
        frame: &PerceptionFrame,
        memory_recall: &FinalizedMemoryRecall,
    ) -> Result<GpuMemoryContextUpload, ScaffoldContractError> {
        let slot = self.slot.ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let r = slot.record();
        let binding = alife_gpu_backend::GpuPerceptionFrameBinding {
            perception_header_index: 0,
            slot: r.slot,
            slot_generation: r.slot_generation,
            tick: frame.tick(),
            candidate_count: frame.candidates().len() as u16,
            base_frame_digest: frame.base_digest(),
            context_digest: frame.context().canonical_digest(),
            final_frame_digest: frame.frame_digest(),
        };
        GpuMemoryContextUpload::try_from_finalized_runtime(
            frame,
            memory_recall,
            binding,
            slot,
            self.input.forecast_enabled,
        )
        .map_err(upload_error)?
        .bind_neural_receptor_effects(self.input.canonical.receptor_effects)
        .map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)
    }

    pub(super) fn prepare(&self, measure: bool) -> Result<CpuPreparationOutcome, ScaffoldContractError> {
        catch_unwind(AssertUnwindSafe(|| prepare_cpu_row(self, measure)))
            .map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)
    }
}

fn prepare_cpu_row(job: &CpuPreparationJob<'_>, measure: bool) -> CpuPreparationOutcome {
    if job.input.approximate_cache.is_some() {
        return super::approximate_cognition::prepare_row(job, measure);
    }
    let (Some(memory), Some(topology), Some(predictor)) = (job.memory, job.topology, job.predictor) else {
        return CpuPreparationOutcome {
            approximate_cache: None,
            result: Err(ScaffoldContractError::BrainOwnershipMismatch),
            stage: "baseline recall",
            hysteresis: None,
            timing: Default::default(),
        };
    };
    let input = job.input;
    let outcome = alife_runtime::canonical_preparation::prepare_canonical_game_frame(
        &input.canonical,
        memory,
        topology,
        predictor,
        measure,
    );
    let (mut timing, mut stage) = (outcome.timing, outcome.stage);
    let result = outcome.result.and_then(|prepared| {
        let started = measure.then(Instant::now);
        stage = "GPU memory upload";
        let memory_upload = job.upload(&prepared.frame, &prepared.memory_recall)?;
        timing.gpu_upload_task_ns = timing.gpu_upload_task_ns.saturating_add(started.map_or(0, elapsed_ns));
        Ok(PreparedCpuFrame { frame: prepared.frame, memory_recall: prepared.memory_recall, memory_upload })
    });
    CpuPreparationOutcome { approximate_cache: None, result, stage, hysteresis: outcome.hysteresis, timing }
}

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

// Both the live tick and the workbench borrow per-owner data only inside a
// joined scope. An unavailable pool falls back to the identical serial path.
pub(super) fn worker_pool(workers: usize) -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    if workers < 2 {
        return None;
    }
    POOL.get_or_init(|| {
        let available = thread::available_parallelism().map_or(1, usize::from);
        let max_workers =
            if cfg!(feature = "hot-weight-workbench") { 8 } else { available.saturating_sub(1).clamp(1, 7) };
        let budget = available.min(max_workers);
        if budget < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(budget)
            .thread_name(|i| format!("alife-preparation-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

pub(super) fn run_parallel_mut<T: Send, F: Fn(&mut T) + Sync>(items: &mut [T], workers: usize, func: F) {
    if let Some(pool) = worker_pool(workers.min(items.len() / 2)) {
        let grain = items.len().div_ceil(workers);
        let f = &func;
        pool.install(|| items.par_chunks_mut(grain).for_each(|chunk| chunk.iter_mut().for_each(f)));
    } else {
        items.iter_mut().for_each(func);
    }
}

pub(super) fn will_run_parallel_map(items_len: usize, workers: usize) -> bool {
    worker_pool(workers.min(items_len / 2)).is_some()
}

pub(super) fn will_run_parallel_cpu_rows(jobs_len: usize, workers: usize) -> bool {
    worker_pool(workers.min(jobs_len)).is_some()
}

pub(super) fn run_parallel_map<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(
    items: &[T],
    workers: usize,
    func: F,
) -> Vec<R> {
    if let Some(pool) = worker_pool(workers.min(items.len() / 2)) {
        let grain = items.len().div_ceil(workers);
        let f = &func;
        pool.install(|| items.par_chunks(grain).flat_map_iter(|chunk| chunk.iter().map(f)).collect())
    } else {
        items.iter().map(func).collect()
    }
}

struct ChunkLocalGuard<'a, L: Default, F: Fn(L)> {
    local: L,
    finish: &'a F,
}

impl<L: Default, F: Fn(L)> Drop for ChunkLocalGuard<'_, L, F> {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            (self.finish)(std::mem::take(&mut self.local));
        }
    }
}

pub(super) fn run_parallel_map_with_chunk_local<T: Sync, R: Send, L: Default>(
    items: &[T],
    workers: usize,
    map_item: impl Fn(&T, &mut L) -> R + Sync,
    finish_chunk: impl Fn(L) + Sync,
) -> Vec<R> {
    if let Some(pool) = worker_pool(workers.min(items.len() / 2)) {
        let grain = items.len().div_ceil(workers);
        let map_item = &map_item;
        let finish_chunk = &finish_chunk;
        pool.install(|| {
            items
                .par_chunks(grain)
                .flat_map_iter(|chunk| {
                    let mut guard = ChunkLocalGuard { local: L::default(), finish: finish_chunk };
                    chunk.iter().map(move |item| map_item(item, &mut guard.local))
                })
                .collect()
        })
    } else {
        let mut local = L::default();
        let out = items.iter().map(|item| map_item(item, &mut local)).collect();
        finish_chunk(local);
        out
    }
}

fn prepare_cpu_rows_inner(
    jobs: &[CpuPreparationJob<'_>],
    workers: usize,
    measure: bool,
    #[cfg(test)] faults: &PreparationFaults,
) -> Result<Vec<CpuPreparationOutcome>, ScaffoldContractError> {
    #[cfg(test)]
    let workers = if faults.spawn_failure { 1 } else { workers };
    let prepare = |(_index, row): (usize, &CpuPreparationJob<'_>)| {
        #[cfg(test)]
        {
            if let Some(v) = faults.visits.get(_index) {
                v.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if faults.panic_row == Some(_index) {
                std::panic::resume_unwind(Box::new("injected CPU preparation panic"));
            }
        }
        prepare_cpu_row(row, measure)
    };
    // Commit results in input order only after every task has joined. A panic
    // on any row invalidates the entire batch before the staged tick can seal.
    catch_unwind(AssertUnwindSafe(|| {
        if let Some(pool) = worker_pool(workers.min(jobs.len())) {
            let grain = jobs.len().div_ceil(workers);
            pool.install(|| {
                jobs.par_chunks(grain)
                    .enumerate()
                    .flat_map_iter(|(chunk, rows)| (chunk * grain..).zip(rows).map(prepare))
                    .collect()
            })
        } else {
            jobs.iter().enumerate().map(prepare).collect()
        }
    }))
    .map_err(|_| ScaffoldContractError::InvalidDecisionEvidence)
}

#[cfg(test)]
#[path = "cpu_preparation_tests.rs"]
mod tests;

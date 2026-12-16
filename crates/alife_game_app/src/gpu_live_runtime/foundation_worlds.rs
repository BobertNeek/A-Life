//! Baseline collector: independent ordinary worlds sharing one GPU device.
use super::*;

pub struct FoundationTrainingWorldSpec {
    pub world: HeadlessWorld,
    pub deterministic_seed: u64,
    pub brain_class: BrainScaleTier,
    pub sensor_profile: SensorProfile,
    pub archive_config: LineageLibraryConfig,
    pub source_run_id: String,
    pub learned_capture_policy: ArchiveLearnedCapturePolicy,
    pub sampling: alife_gpu_backend::GpuTrainingSamplingConfig,
}

pub struct FoundationTrainingWorldRound {
    pub world_index: usize,
    pub tick_before: Tick,
    pub tick_after: Tick,
    pub outcome: GpuLiveTickOutcome,
    pub steps: Vec<FoundationTrainingStep>,
}

pub struct FoundationTrainingDeviceRound {
    pub elapsed_seconds: f64,
    pub worlds: Vec<FoundationTrainingWorldRound>,
}

pub struct FoundationTrainingSharedDevice {
    runtimes: Vec<GpuLiveBrainRuntime>,
    organism_owners: BTreeMap<u64, usize>,
    failed: bool,
}

impl FoundationTrainingSharedDevice {
    pub fn new(
        backend: GpuClosedLoopBackend,
        worlds: Vec<FoundationTrainingWorldSpec>,
    ) -> Result<Self, GameAppShellError> {
        if !(1..=8).contains(&worlds.len()) {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let mut owners = BTreeMap::new();
        for (i, spec) in worlds.iter().enumerate() {
            spec.sampling.validate()?;
            spec.world.validate_organism_bindings()?;
            for rec in spec.world.organism_registry().iter() {
                if owners.insert(rec.organism_id().raw(), i).is_some() {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                }
            }
        }
        if owners.len() > backend.runtime_profile().max_hot_brains as usize {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let mut backends = Vec::with_capacity(worlds.len());
        for _ in 1..worlds.len() {
            backends.push(backend.new_staging_like_live()?);
        }
        backends.insert(0, backend);
        let runtimes = backends
            .into_iter()
            .zip(worlds)
            .map(|(b, s)| {
                GpuLiveBrainRuntime::new_profiled_foundation_training(
                    b,
                    s.world,
                    s.deterministic_seed,
                    s.brain_class,
                    s.sensor_profile,
                    s.archive_config,
                    s.source_run_id,
                    s.learned_capture_policy,
                    s.sampling,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cohort = Self { runtimes, organism_owners: owners, failed: false };
        cohort.validate_device_budget()?;
        Ok(cohort)
    }

    pub fn world_count(&self) -> usize {
        self.runtimes.len()
    }

    pub fn runtime_mut(&mut self, world_index: usize) -> Option<&mut GpuLiveBrainRuntime> {
        (!self.failed).then(|| self.runtimes.get_mut(world_index)).flatten()
    }

    fn validate_ownership(&mut self) -> Result<(), GameAppShellError> {
        self.validate_device_budget()?;
        for (i, rt) in self.runtimes.iter().enumerate() {
            for rec in rt.world.organism_registry().iter() {
                let raw = rec.organism_id().raw();
                if let Some(&owner) = self.organism_owners.get(&raw) {
                    if owner != i {
                        return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                    }
                } else {
                    self.organism_owners.insert(raw, i);
                }
            }
        }
        Ok(())
    }

    fn validate_device_budget(&self) -> Result<(), GameAppShellError> {
        let profile = self.runtimes[0].backend.runtime_profile();
        let (mut logical, mut physical, mut brains) = (0u64, 0u64, 0u64);
        for rt in &self.runtimes {
            let r = rt.backend.admission_receipt();
            logical =
                logical.checked_add(r.logical_committed_bytes).ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
            physical = physical
                .checked_add(r.physical_allocated_bytes)
                .ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
            brains += u64::from(r.live_brains);
        }
        if logical > profile.logical_neural_heap_budget_bytes
            || physical > profile.physical_allocation_ceiling_bytes
            || brains > u64::from(profile.max_hot_brains)
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        Ok(())
    }

    pub fn tick_round(&mut self) -> Result<FoundationTrainingDeviceRound, GameAppShellError> {
        if self.failed {
            return Err(ScaffoldContractError::NeuralBackendUnavailable.into());
        }
        let started = Instant::now();
        let result = (|| {
            self.validate_ownership()?;
            let mut worlds = Vec::with_capacity(self.runtimes.len());
            for (world_index, rt) in self.runtimes.iter_mut().enumerate() {
                let tick_before = rt.world.tick();
                let outcome = rt.tick_outcome()?;
                let tick_after = rt.world.tick();
                let steps = rt.take_foundation_training_steps();
                for s in &steps {
                    if self.organism_owners.get(&s.frame.organism_id().raw()) != Some(&world_index)
                        || s.behavior.organism_id != s.frame.organism_id().raw()
                        || s.behavior.tick != s.frame.tick().raw()
                        || s.patch.header().organism_id != s.frame.organism_id()
                    {
                        return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                    }
                }
                worlds.push(FoundationTrainingWorldRound { world_index, tick_before, tick_after, outcome, steps });
            }
            self.validate_ownership()?;
            Ok(FoundationTrainingDeviceRound { elapsed_seconds: started.elapsed().as_secs_f64(), worlds })
        })();
        if result.is_err() {
            self.failed = true;
            for rt in &mut self.runtimes {
                rt.backend.fail_stop(GpuSessionFailStopCause::CheckpointRestoreFailed);
                rt.last_foundation_training_steps.clear();
                rt.recent_foundation_activity.clear();
            }
        }
        result
    }
}

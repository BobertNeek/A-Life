//! Isolated duplicate-organism residency for research calibration.
mod snapshots;
use super::*;
use crate::{
    GpuBrainCheckpointSnapshot, GpuBrainRestoreRequest, GpuTrainingSamplingConfig, GpuV11SparseEdge,
};
use alife_core::{
    ExperienceSequenceId, N2048LivePolicyTransition, NeuralReceptorEffects,
    NeuralReceptorPhenotype, Tick, WorkbenchDecisionRowSeal,
};
pub use snapshots::*;
use std::num::NonZeroU32;

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum WorkbenchGpuError {
    #[error("workbench capacity: {0}")]
    CapacityExceeded(String),
    #[error("{0}")]
    Recoverable(#[from] ScaffoldContractError),
    #[error("workbench backend lost: {0}")]
    BackendLost(ScaffoldContractError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkbenchAdapterSelector {
    pub backend_api: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_digest: [u64; 4],
    pub software_runtime_test: bool,
}

pub struct PreselectedGpuAdapter {
    adapter: wgpu::Adapter,
    preview: GpuHardwareReceipt,
    budget: GpuRuntimeBudget,
    software_runtime_test: bool,
}

impl PreselectedGpuAdapter {
    pub fn hardware_preview(&self) -> &GpuHardwareReceipt {
        &self.preview
    }

    pub fn runtime_budget(&self) -> &GpuRuntimeBudget {
        &self.budget
    }

    pub fn selector(&self) -> WorkbenchAdapterSelector {
        WorkbenchAdapterSelector {
            backend_api: self.preview.backend_api.clone(),
            vendor_id: self.preview.vendor_id,
            device_id: self.preview.device_id,
            driver_digest: self.preview.driver_digest,
            software_runtime_test: self.software_runtime_test,
        }
    }
}

#[derive(Clone)]
pub struct GpuTypedCutSnapshot {
    pub phenotype: BrainPhenotype,
    pub checkpoint: GpuBrainCheckpointSnapshot,
    pub topology: GpuLiveTopologyCheckpointV1,
    pub activity: GpuActivityRestoreInput,
    developmental_plasticity: crate::GpuDevelopmentalPlasticity,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct WorkbenchSubmissionTelemetry {
    pub inference_queue_submits: u64,
    pub activation_readback_queue_submits: u64,
    pub eligibility_discard_queue_submits: u64,
    pub learning_queue_submits: u64,
    pub rewind_queue_submits: u64,
    pub policy_broadcast_queue_submits: u64,
    pub gpu_wall_ns: u64,
}

pub(super) struct WorkbenchResidency {
    next_generation: u32,
    admitted_slots: usize,
    reserved_staging_bytes: u64,
    clones: BTreeSet<u32>,
    pristine: BTreeSet<u32>,
    cached_vram_bytes: Arc<AtomicU64>,
    neural_receptor_cache: BTreeMap<[u64; 4], NeuralReceptorPhenotype>,
    pub(super) telemetry: WorkbenchSubmissionTelemetry,
    #[cfg(feature = "gpu-tests")]
    reject_discard: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
pub struct WorkbenchPressureControl {
    pub completed_gpu_time_ns: u64,
    pub logical_heap_used_bytes: u64,
    pub logical_heap_capacity_bytes: u64,
}

pub struct WorkbenchTickInput<'a> {
    pub tick_input: GpuClosedLoopMemoryTickInput<'a>,
    pub neural_receptors: &'a NeuralReceptorFrame,
    pub sampling: GpuTrainingSamplingConfig,
    pub room_index: usize,
    pub eval_revision: u64,
    pub expected_sequence_id: ExperienceSequenceId,
    pub expected_outcome_tick: Tick,
}

pub struct WorkbenchRowToken {
    handle: GpuBrainHandle,
    pending: PendingEligibilityReceipt,
    receptors: NeuralReceptorFrame,
    room_index: usize,
    eval_revision: u64,
    sequence_id: ExperienceSequenceId,
    outcome_tick: Tick,
}

impl WorkbenchRowToken {
    pub fn handle(&self) -> GpuBrainHandle {
        self.handle
    }
    pub fn room_index(&self) -> usize {
        self.room_index
    }
    pub fn eval_revision(&self) -> u64 {
        self.eval_revision
    }
    pub fn row_seal(&self) -> WorkbenchDecisionRowSeal {
        WorkbenchDecisionRowSeal {
            backend_instance_id: self.handle.backend_instance_id,
            handle_generation: NonZeroU32::new(self.handle.generation)
                .expect("admitted generation"),
        }
    }
}

/// Owns the exact validated patch and receptor frame. Later stages have no
/// opportunity to substitute caller-supplied data.
pub struct WorkbenchOutcomeBinding {
    token: WorkbenchRowToken,
    patch: ExperiencePatch,
    digest: [u64; 4],
}

impl WorkbenchOutcomeBinding {
    pub fn patch(&self) -> &ExperiencePatch {
        &self.patch
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkbenchPlasticity {
    Active,
    Frozen,
}

impl GpuClosedLoopBackend {
    pub fn preselect_required_adapter(
        profile: GpuRuntimeProfile,
    ) -> Result<PreselectedGpuAdapter, ScaffoldContractError> {
        Self::preselect_workbench_adapter(profile, false, None)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn preselect_software_vulkan_runtime_test_adapter(
        profile: GpuRuntimeProfile,
    ) -> Result<PreselectedGpuAdapter, ScaffoldContractError> {
        Self::preselect_workbench_adapter(profile, true, None)
    }

    pub fn preselect_matching_adapter(
        profile: GpuRuntimeProfile,
        selector: &WorkbenchAdapterSelector,
    ) -> Result<PreselectedGpuAdapter, ScaffoldContractError> {
        Self::preselect_workbench_adapter(profile, selector.software_runtime_test, Some(selector))
    }

    fn preselect_workbench_adapter(
        profile: GpuRuntimeProfile,
        software: bool,
        selector: Option<&WorkbenchAdapterSelector>,
    ) -> Result<PreselectedGpuAdapter, ScaffoldContractError> {
        profile.validate_contract()?;
        let adapters: Vec<wgpu::Adapter> = if software {
            #[cfg(not(feature = "gpu-tests"))]
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
            #[cfg(feature = "gpu-tests")]
            {
                let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
                descriptor.backends = wgpu::Backends::VULKAN;
                let instance = wgpu::Instance::new(descriptor);
                pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            }
        } else {
            #[cfg_attr(not(test), allow(clippy::unnecessary_filter_map))]
            let hardware_adapters = WgpuDeviceFactory
                .request_adapters()?
                .into_iter()
                .filter_map(|candidate| match candidate {
                    GpuAdapterCandidate::Hardware(adapter) => Some(adapter),
                    #[cfg(test)]
                    GpuAdapterCandidate::Software => None,
                })
                .collect();
            hardware_adapters
        };
        let features = required_device_features();
        let limits = required_device_limits();
        for adapter in adapters {
            let info = adapter.get_info();
            if (info.device_type == wgpu::DeviceType::Cpu) != software
                || backend_slug(info.backend).is_err()
                || !limits.check_limits(&adapter.limits())
                || validate_required_device_features(adapter.features()).is_err()
            {
                continue;
            }
            let preview = hardware_receipt_for_generation(&info, features, features, &limits, 1)?;
            let budget =
                GpuRuntimeBudget::from_device(profile, features, &limits, preview.limits_digest)?;
            let selected = PreselectedGpuAdapter {
                adapter,
                preview,
                budget,
                software_runtime_test: software,
            };
            if selector.is_none_or(|required| &selected.selector() == required) {
                return Ok(selected);
            }
        }
        Err(ScaffoldContractError::NeuralBackendUnavailable)
    }

    pub fn new_production_from_preselected_adapter(
        selected: PreselectedGpuAdapter,
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        Self::open_preselected_adapter(selected, profile)
    }

    pub fn new_workbench_from_preselected_adapter(
        selected: PreselectedGpuAdapter,
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        let mut backend = Self::open_preselected_adapter(selected, profile)?;
        backend.workbench = Some(WorkbenchResidency {
            next_generation: 1,
            admitted_slots: 1,
            reserved_staging_bytes: 0,
            clones: BTreeSet::new(),
            pristine: BTreeSet::new(),
            cached_vram_bytes: Arc::new(AtomicU64::new(0)),
            neural_receptor_cache: BTreeMap::new(),
            telemetry: WorkbenchSubmissionTelemetry::default(),
            #[cfg(feature = "gpu-tests")]
            reject_discard: None,
        });
        backend
            .set_workbench_admitted_wave_slots(1)
            .map_err(|_| ScaffoldContractError::NeuralBackendUnavailable)?;
        Ok(backend)
    }

    pub fn new_workbench_required(
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        Self::new_workbench_from_preselected_adapter(
            Self::preselect_required_adapter(profile)?,
            profile,
        )
    }

    #[cfg(feature = "gpu-tests")]
    pub fn new_workbench_software_vulkan_runtime_test(
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        Self::new_workbench_from_preselected_adapter(
            Self::preselect_software_vulkan_runtime_test_adapter(profile)?,
            profile,
        )
    }

    fn open_preselected_adapter(
        selected: PreselectedGpuAdapter,
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        profile.validate_contract()?;
        let features = required_device_features();
        let (device, queue) = WgpuDeviceFactory.request_device(
            &selected.adapter,
            &wgpu::DeviceDescriptor {
                label: Some("alife-calibration-device"),
                required_features: features,
                required_limits: required_device_limits(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                trace: wgpu::Trace::Off,
            },
        )?;
        let lost = Arc::new(AtomicBool::new(false));
        let marker = Arc::clone(&lost);
        device.set_device_lost_callback(move |_, _| marker.store(true, Ordering::Release));
        let hardware = build_hardware_receipt(
            &selected.adapter.get_info(),
            features,
            device.features(),
            &device.limits(),
        )?;
        let mut preview = selected.preview;
        preview.generation = hardware.generation;
        if hardware != preview {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        #[allow(unused_mut)]
        let mut backend = Self::from_required_gpu(
            RequiredGpuDevice {
                adapter: selected.adapter,
                device,
                queue,
                hardware,
                lost,
            },
            profile,
        )?;
        #[cfg(feature = "gpu-tests")]
        {
            backend.offline_software_runtime_test = selected.software_runtime_test;
        }
        Ok(backend)
    }

    fn workbench_ready(&self) -> Result<&WorkbenchResidency, WorkbenchGpuError> {
        if self.device_lost.load(Ordering::Acquire) || !matches!(self.state, GpuBackendState::Ready)
        {
            return Err(WorkbenchGpuError::BackendLost(
                ScaffoldContractError::NeuralBackendUnavailable,
            ));
        }
        self.workbench
            .as_ref()
            .ok_or_else(|| ScaffoldContractError::BrainOwnershipMismatch.into())
    }

    fn workbench_error(&self, error: ScaffoldContractError) -> WorkbenchGpuError {
        if self.device_lost.load(Ordering::Acquire) || !matches!(self.state, GpuBackendState::Ready)
        {
            WorkbenchGpuError::BackendLost(error)
        } else {
            WorkbenchGpuError::Recoverable(error)
        }
    }

    fn clone_resident(
        &self,
        handle: GpuBrainHandle,
    ) -> Result<&ResidentBrainSlot, WorkbenchGpuError> {
        let workbench = self.workbench_ready()?;
        self.validate_handle_backend(handle)?;
        if !workbench.clones.contains(&handle.generation) {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        Ok(self
            .class_buckets
            .get(&handle.class_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .resident(handle)?)
    }

    fn checked_workbench_slots(
        &self,
        handles: &[GpuBrainHandle],
        quiescent: bool,
    ) -> Result<(), WorkbenchGpuError> {
        self.workbench_ready()?;
        let mut seen = BTreeSet::new();
        for &handle in handles {
            let slot = self.clone_resident(handle)?;
            if !seen.insert(handle.generation)
                || (quiescent
                    && (slot.pending_eligibility.is_some()
                        || slot.pending_eligibility_record.is_some()
                        || slot.v11.pending_lifetime_synapse().is_some()))
            {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
        }
        Ok(())
    }

    pub fn preflight_workbench_wave_slots(
        selected: &PreselectedGpuAdapter,
        profile: GpuRuntimeProfile,
        requested: usize,
    ) -> Result<usize, WorkbenchGpuError> {
        (1..=requested)
            .rev()
            .find(|&count| wave_allocation(profile, &selected.budget, count).is_ok())
            .ok_or_else(|| {
                WorkbenchGpuError::CapacityExceeded("no wave fits the adapter budget".into())
            })
    }

    pub fn set_workbench_admitted_wave_slots(
        &mut self,
        count: usize,
    ) -> Result<(), WorkbenchGpuError> {
        let current = self.workbench_ready()?;
        if count < current.clones.len() {
            return Err(WorkbenchGpuError::CapacityExceeded(
                "wave is smaller than the active clone population".into(),
            ));
        }
        let reserved = wave_allocation(self.runtime_profile, &self.runtime_budget, count)?;
        if self
            .admission
            .physical_allocated_bytes
            .saturating_add(reserved)
            .saturating_add(current.cached_vram_bytes.load(Ordering::Acquire))
            > self.runtime_budget.physical_allocation_ceiling_bytes
        {
            return Err(WorkbenchGpuError::CapacityExceeded(
                "live arena, cache and staging exceed the device budget".into(),
            ));
        }
        let state = self.workbench.as_mut().expect("workbench validated");
        state.admitted_slots = count;
        state.reserved_staging_bytes = reserved;
        Ok(())
    }

    pub fn can_admit_workbench_scratch(&self, count: usize) -> Result<bool, WorkbenchGpuError> {
        let state = self.workbench_ready()?;
        if state.clones.len().saturating_add(count) > state.admitted_slots {
            return Ok(false);
        }
        let free = self
            .class_buckets
            .get(&BrainCapacityClass::N2048_ID.raw())
            .map_or(0, |pool| {
                pool.chunks.iter().map(|chunk| chunk.free_slots.len()).sum()
            });
        let remaining = count.saturating_sub(free);
        let chunk_size = u32::from(self.runtime_profile.growth_chunk_slots);
        let chunk_count = remaining.div_ceil(chunk_size as usize);
        let added = if chunk_count == 0 {
            0
        } else {
            GpuFixedClassArenaPlan::new(
                BrainCapacityClass::n2048(),
                chunk_size,
                self.runtime_budget.physical_allocation_ceiling_bytes,
            )
            .map_err(map_gpu_contract_error)?
            .aggregate_resident_bytes()
            .saturating_mul(chunk_count as u64)
        };
        Ok(self
            .check_workbench_chunk_growth(
                self.admission
                    .physical_allocated_bytes
                    .saturating_add(added),
            )
            .is_ok())
    }

    pub fn workbench_submission_telemetry(&self) -> WorkbenchSubmissionTelemetry {
        self.workbench
            .as_ref()
            .map_or(WorkbenchSubmissionTelemetry::default(), |state| {
                state.telemetry
            })
    }

    #[cfg(feature = "gpu-tests")]
    pub fn force_discard_rejection_for_handle_for_test(
        &mut self,
        handle: GpuBrainHandle,
    ) -> Result<(), WorkbenchGpuError> {
        self.clone_resident(handle)?;
        self.workbench
            .as_mut()
            .expect("validated workbench")
            .reject_discard = Some(handle.generation);
        Ok(())
    }

    pub(super) fn check_workbench_chunk_growth(
        &self,
        physical: u64,
    ) -> Result<(), ScaffoldContractError> {
        if self.workbench.as_ref().is_some_and(|state| {
            physical
                .saturating_add(state.reserved_staging_bytes)
                .saturating_add(state.cached_vram_bytes.load(Ordering::Acquire))
                > self.runtime_budget.physical_allocation_ceiling_bytes
        }) {
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        Ok(())
    }

    pub fn set_controlled_pressure_for_workbench_parity(
        &mut self,
        control: Option<WorkbenchPressureControl>,
    ) {
        self.workbench_pressure = control;
    }

    pub fn verify_resident_live_topology_against_expected(
        &self,
        handle: GpuBrainHandle,
        phenotype: &BrainPhenotype,
        source: &crate::GpuV11Checkpoint,
        branches: &DendriticBranchSet,
    ) -> Result<(), WorkbenchGpuError> {
        self.verify_resident_live_topology_against_expected_vnext(
            handle,
            phenotype,
            source,
            branches,
            &source.vnext_config,
            &source.vnext_sparse_edges,
        )
    }

    pub fn verify_resident_live_topology_against_expected_vnext(
        &self,
        handle: GpuBrainHandle,
        phenotype: &BrainPhenotype,
        source: &crate::GpuV11Checkpoint,
        branches: &DendriticBranchSet,
        vnext_config: &alife_core::VNextNeuralConfig,
        vnext_sparse_edges: &[GpuV11SparseEdge],
    ) -> Result<(), WorkbenchGpuError> {
        if self.workbench.is_some() {
            self.checked_workbench_slots(&[handle], true)?;
        } else if self.device_lost.load(Ordering::Acquire)
            || !matches!(self.state, GpuBackendState::Ready)
        {
            return Err(WorkbenchGpuError::BackendLost(
                ScaffoldContractError::NeuralBackendUnavailable,
            ));
        }
        self.validate_handle_backend(handle)?;
        let resident = self.class_buckets[&handle.class_id.raw()].resident(handle)?;
        self.ensure_workbench_staging_headroom(
            (resident.ranges.immutable_plan_words.len()
                + resident.ranges.immutable_weight_words.len()
                + resident.ranges.mutable_state_words.len()) as u64
                * 4,
        )?;
        let mut expected = source.clone();
        expected.dendritic_branches = branches.clone();
        expected.vnext_config = *vnext_config;
        let mut sorted_edges = vnext_sparse_edges.to_vec();
        sorted_edges.sort_by_key(|edge| (edge.target, edge.source, edge.route));
        expected.vnext_sparse_edges = sorted_edges;
        if vnext_config.kv_scratchpad_enabled && expected.vnext_kv_scratchpad.is_empty() {
            expected.vnext_kv_scratchpad = vec![0.0; alife_core::VNEXT_KV_LEN];
        } else if !vnext_config.kv_scratchpad_enabled {
            expected.vnext_kv_scratchpad.clear();
        }
        let compiled = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(phenotype, expected)?;
        let actual = self
            .checkpoint_live_topology_internal(handle)
            .map_err(|e| self.workbench_error(e))?;
        if actual != compiled {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
        }
        Ok(())
    }

    pub fn capture_portable_typed_cut_from_production(
        &mut self,
        handle: GpuBrainHandle,
        tick: Tick,
    ) -> Result<GpuTypedCutSnapshot, ScaffoldContractError> {
        self.require_production()?;
        self.capture_typed_cut(handle, tick)
    }

    pub fn capture_workbench_typed_cut(
        &mut self,
        handle: GpuBrainHandle,
        tick: Tick,
    ) -> Result<GpuTypedCutSnapshot, WorkbenchGpuError> {
        self.checked_workbench_slots(&[handle], true)?;
        let slot = self.clone_resident(handle)?;
        self.ensure_workbench_staging_headroom(
            slot.ranges.mutable_state_words.len().max(
                slot.ranges.immutable_plan_words.len() + slot.ranges.immutable_weight_words.len(),
            ) as u64
                * 4,
        )?;
        self.capture_typed_cut(handle, tick).map_err(|error| {
            self.mark_device_lost();
            WorkbenchGpuError::BackendLost(error)
        })
    }

    fn capture_typed_cut(
        &mut self,
        handle: GpuBrainHandle,
        tick: Tick,
    ) -> Result<GpuTypedCutSnapshot, ScaffoldContractError> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let slot = self
            .class_buckets
            .get(&handle.class_id.raw())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
            .resident(handle)?;
        if slot.pending_eligibility.is_some()
            || slot.pending_eligibility_record.is_some()
            || slot.v11.pending_lifetime_synapse().is_some()
            || !self.sleep_jobs.is_empty()
        {
            return Err(ScaffoldContractError::LearningEvidenceMismatch);
        }
        let phenotype = slot.phenotype.clone();
        let developmental_plasticity = slot.developmental_plasticity.clone();
        let activity = portable_activity(tick, self.snapshot_activity_state(handle)?)?;
        let topology = self.checkpoint_live_topology_internal(handle)?;
        let checkpoint = self.snapshot_brain_internal(handle, tick)?;
        Ok(GpuTypedCutSnapshot {
            phenotype,
            checkpoint,
            topology,
            activity,
            developmental_plasticity,
        })
    }

    pub fn restore_workbench_clone_from_typed_cut(
        &mut self,
        cut: &GpuTypedCutSnapshot,
    ) -> Result<GpuBrainHandle, WorkbenchGpuError> {
        let state = self.workbench_ready()?;
        if state.clones.len() >= state.admitted_slots {
            return Err(WorkbenchGpuError::CapacityExceeded(
                "all admitted wave slots are occupied".into(),
            ));
        }
        self.ensure_workbench_staging_headroom(
            state.reserved_staging_bytes / state.admitted_slots as u64,
        )?;
        let generation = state.next_generation;
        let next_generation = generation
            .checked_add(1)
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let parts = cut.checkpoint.clone().into_parts();
        GpuBrainRestoreRequest::try_new(cut.checkpoint.clone())?;
        if cut.phenotype.brain_class_id() != BrainCapacityClass::N2048_ID
            || parts.phenotype_hash != cut.phenotype.phenotype_hash()
            || cut.topology.phenotype_hash != parts.phenotype_hash
            || parts.pending_eligibility.is_some()
            || cut
                .topology
                .v11_checkpoint
                .pending_lifetime_synapse
                .is_some()
        {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        let handle = self
            .insert_brain_inner(
                parts.organism_id,
                cut.phenotype.clone(),
                false,
                Some(generation),
            )
            .map_err(|error| match self.workbench_error(error) {
                WorkbenchGpuError::Recoverable(ScaffoldContractError::NeuralBackendUnavailable) => {
                    WorkbenchGpuError::CapacityExceeded("cannot allocate a clone arena".into())
                }
                other => other,
            })?;
        let state = self.workbench.as_mut().expect("workbench validated");
        state.next_generation = next_generation;
        state.clones.insert(generation);
        if let Err(error) = self.restore_cut_into_clone(handle, cut) {
            self.remove_workbench_clones_batch(&[handle])?;
            return Err(error);
        }
        self.workbench
            .as_mut()
            .expect("validated workbench")
            .pristine
            .insert(generation);
        Ok(handle)
    }

    fn restore_cut_into_clone(
        &mut self,
        handle: GpuBrainHandle,
        cut: &GpuTypedCutSnapshot,
    ) -> Result<(), WorkbenchGpuError> {
        let result = (|| {
            self.restore_live_topology_checkpoint_internal(handle, &cut.topology)?;
            self.restore_brain_inner(
                handle,
                cut.checkpoint.clone().into_parts(),
                cut.checkpoint.canonical_digest(),
            )?;
            self.restore_activity_state_internal(handle, cut.activity.clone())?;
            let slot = self
                .class_buckets
                .get_mut(&handle.class_id.raw())
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?
                .resident_mut(handle)?;
            slot.developmental_plasticity = cut.developmental_plasticity.clone();
            Ok(())
        })();
        if let Err(error) = result {
            self.mark_device_lost();
            return Err(WorkbenchGpuError::BackendLost(error));
        }
        Ok(())
    }

    pub fn remove_workbench_clones_batch(
        &mut self,
        handles: &[GpuBrainHandle],
    ) -> Result<(), WorkbenchGpuError> {
        self.checked_workbench_slots(handles, true)?;
        for &handle in handles {
            if let Err(error) = self.remove_brain_inner(handle, false) {
                self.mark_device_lost();
                return Err(WorkbenchGpuError::BackendLost(error));
            }
            let state = self.workbench.as_mut().expect("workbench validated");
            state.clones.remove(&handle.generation);
            state.pristine.remove(&handle.generation);
        }
        Ok(())
    }

    pub fn cleanup_failed_workbench_wave(
        &mut self,
        handles: &[GpuBrainHandle],
    ) -> Result<(), WorkbenchGpuError> {
        self.checked_workbench_slots(handles, false)?;
        for &handle in handles {
            let pending = self.clone_resident(handle)?.pending_eligibility;
            if let Some(pending) = pending {
                if let Err(error) =
                    self.discard_pending_eligibility_internal(handle, pending.identity())
                {
                    self.mark_device_lost();
                    return Err(WorkbenchGpuError::BackendLost(error));
                }
            }
        }
        self.remove_workbench_clones_batch(handles)
    }

    pub fn install_workbench_policy_and_branches_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        transition: Option<&N2048LivePolicyTransition>,
        branches: Option<&DendriticBranchSet>,
    ) -> Result<Vec<GpuBrainHandle>, WorkbenchGpuError> {
        self.install_workbench_policy_and_vnext_batch(handles, transition, branches, None, None)
    }

    pub fn install_workbench_policy_and_vnext_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        transition: Option<&N2048LivePolicyTransition>,
        branches: Option<&DendriticBranchSet>,
        vnext_config: Option<&alife_core::VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[GpuV11SparseEdge]>,
    ) -> Result<Vec<GpuBrainHandle>, WorkbenchGpuError> {
        self.checked_workbench_slots(handles, true)?;
        if handles.is_empty() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        self.install_calibration_batch(
            handles,
            transition,
            branches,
            vnext_config,
            vnext_sparse_edges,
        )
    }

    /// Uploads distinct dendritic/vNext policies to disjoint workbench clone
    /// handle groups in a single GPU submission (used by `evaluate_population`).
    pub fn install_workbench_per_group_vnext_policies(
        &mut self,
        groups: &[(
            &[GpuBrainHandle],
            &DendriticBranchSet,
            &alife_core::VNextNeuralConfig,
            &[GpuV11SparseEdge],
        )],
    ) -> Result<(), WorkbenchGpuError> {
        use wgpu::util::DeviceExt;
        let all_handles: Vec<GpuBrainHandle> = groups
            .iter()
            .flat_map(|(handles, _, _, _)| handles.iter().copied())
            .collect();
        if all_handles.is_empty() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        self.checked_workbench_slots(&all_handles, true)?;
        self.ensure_ready()
            .map_err(WorkbenchGpuError::BackendLost)?;
        let mut prepared_groups = Vec::with_capacity(groups.len());
        let mut total_staging_bytes = 0_u64;
        for &(handles, branches, cfg, edges) in groups {
            if handles.is_empty() {
                continue;
            }
            let mut slot_updates = Vec::with_capacity(handles.len());
            let mut packed_words: Option<Vec<u32>> = None;
            for &handle in handles {
                self.validate_handle_backend(handle)?;
                let pool = self
                    .class_buckets
                    .get(&handle.class_id.raw())
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                let slot = pool.resident(handle)?;
                if slot.pending_eligibility.is_some()
                    || slot.pending_eligibility_record.is_some()
                    || slot.v11.pending_lifetime_synapse().is_some()
                    || self.sleep_jobs.values().any(|job| job.handle == handle)
                    || cfg.kv_scratchpad_enabled != slot.v11.vnext_config().kv_scratchpad_enabled
                {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                }
                if branches.branches().len()
                    > usize::from(
                        slot.phenotype
                            .cognitive_architecture()
                            .dendritic_branch_capacity(),
                    )
                {
                    return Err(ScaffoldContractError::InvalidSparseProjectionSchema.into());
                }
                let mut v11 = slot.v11.clone();
                v11.set_dendritic_branches(branches.clone())?;
                v11.set_vnext_config(*cfg)?;
                v11.set_vnext_sparse_edges(edges.to_vec())?;
                if packed_words.is_none() {
                    let words = crate::closed_loop_buffers::pack_dendritic_and_vnext_plan_words(
                        &slot.ranges,
                        slot.brain_slot.record().neuron_count,
                        v11.dendritic_branches(),
                        v11.vnext_config(),
                        v11.vnext_sparse_edges(),
                    )
                    .map_err(map_gpu_contract_error)?;
                    total_staging_bytes =
                        total_staging_bytes.saturating_add(words.len() as u64 * 4);
                    packed_words = Some(words);
                }
                slot_updates.push((handle, slot.ranges.clone(), v11, true));
            }
            prepared_groups.push((packed_words, slot_updates));
        }
        self.ensure_workbench_staging_headroom(total_staging_bytes)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("workbench-population-policy-broadcast"),
            });
        let mut staging = Vec::new();
        for (packed_words, slot_updates) in &prepared_groups {
            if let Some(words) = packed_words {
                let contents = bytemuck::cast_slice(words);
                if !contents.is_empty() {
                    let source =
                        self.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("workbench-dendritic-plan-group"),
                                contents,
                                usage: wgpu::BufferUsages::COPY_SRC,
                            });
                    let byte_len = contents.len() as u64;
                    for (handle, ranges, _, changed) in slot_updates {
                        if *changed {
                            let bucket = self.class_buckets[&handle.class_id.raw()]
                                .bucket_for_handle(*handle)?;
                            bucket
                                .buffers
                                .record_dendritic_plan_slice_upload(
                                    &mut encoder,
                                    ranges,
                                    &source,
                                    byte_len,
                                )
                                .map_err(map_gpu_contract_error)?;
                        }
                    }
                    staging.push(source);
                }
            }
        }
        if !staging.is_empty() {
            let start = std::time::Instant::now();
            self.submit_workbench_and_wait(encoder)?;
            if let Some(state) = self.workbench.as_mut() {
                state.telemetry.policy_broadcast_queue_submits += 1;
                record_elapsed(&mut state.telemetry, start);
            }
        }
        for (_, slot_updates) in prepared_groups {
            for (handle, _, v11, changed) in slot_updates {
                if changed {
                    let resident = self
                        .class_buckets
                        .get_mut(&handle.class_id.raw())
                        .expect("validated class")
                        .resident_mut(handle)
                        .expect("validated clone");
                    resident.v11 = v11;
                    resident.training_phenotype = None;
                }
            }
        }
        Ok(())
    }

    pub fn set_v11_dendritic_branches_for_workbench_export(
        &mut self,
        handle: GpuBrainHandle,
        branches: &DendriticBranchSet,
    ) -> Result<(), WorkbenchGpuError> {
        self.set_v11_vnext_for_workbench_export(handle, branches, None, None)
    }

    pub fn set_v11_vnext_for_workbench_export(
        &mut self,
        handle: GpuBrainHandle,
        branches: &DendriticBranchSet,
        vnext_config: Option<&alife_core::VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[GpuV11SparseEdge]>,
    ) -> Result<(), WorkbenchGpuError> {
        self.require_production()?;
        self.install_calibration_batch(
            &[handle],
            None,
            Some(branches),
            vnext_config,
            vnext_sparse_edges,
        )?;
        Ok(())
    }

    fn install_calibration_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        transition: Option<&N2048LivePolicyTransition>,
        branches: Option<&DendriticBranchSet>,
        vnext_config: Option<&alife_core::VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[GpuV11SparseEdge]>,
    ) -> Result<Vec<GpuBrainHandle>, WorkbenchGpuError> {
        self.ensure_ready()
            .map_err(WorkbenchGpuError::BackendLost)?;
        // Fast path: when no synapse weight transition occurs and KV scratchpad
        // residency does not toggle, only the contiguous dendritic+vNext plan
        // slice changes. Pack it once and broadcast from a single staging buffer
        // instead of running 3 * N_slots full brain compilations.
        if transition.is_none() {
            let mut fast_eligible = true;
            let mut fast_slots = Vec::with_capacity(handles.len());
            let mut packed_words: Option<Vec<u32>> = None;
            let mut packed_key: Option<(u32, u32, u32)> = None;
            for &handle in handles {
                self.validate_handle_backend(handle)?;
                let pool = self
                    .class_buckets
                    .get(&handle.class_id.raw())
                    .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
                let slot = pool.resident(handle)?;
                if slot.pending_eligibility.is_some()
                    || slot.pending_eligibility_record.is_some()
                    || slot.v11.pending_lifetime_synapse().is_some()
                    || self.sleep_jobs.values().any(|job| job.handle == handle)
                {
                    return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
                }
                if let Some(cfg) = vnext_config {
                    if cfg.kv_scratchpad_enabled != slot.v11.vnext_config().kv_scratchpad_enabled {
                        fast_eligible = false;
                        break;
                    }
                }
                let mut v11 = slot.v11.clone();
                if let Some(branches) = branches {
                    if branches.branches().len()
                        > usize::from(
                            slot.phenotype
                                .cognitive_architecture()
                                .dendritic_branch_capacity(),
                        )
                    {
                        return Err(ScaffoldContractError::InvalidSparseProjectionSchema.into());
                    }
                    v11.set_dendritic_branches(branches.clone())?;
                }
                if let Some(cfg) = vnext_config {
                    v11.set_vnext_config(*cfg)?;
                }
                if let Some(edges) = vnext_sparse_edges {
                    v11.set_vnext_sparse_edges(edges.to_vec())?;
                }
                let branch_changed = v11.dendritic_branches() != slot.v11.dendritic_branches()
                    || v11.vnext_config() != slot.v11.vnext_config()
                    || v11.vnext_sparse_edges() != slot.v11.vnext_sparse_edges();
                if branch_changed {
                    let key = (
                        slot.brain_slot.record().neuron_count,
                        slot.ranges.layout.dendritic_branch_words.end
                            - slot.ranges.layout.dendritic_branch_words.start,
                        slot.ranges.layout.vnext_plan_words.end
                            - slot.ranges.layout.vnext_plan_words.start,
                    );
                    if let Some(prev_key) = packed_key {
                        if prev_key != key {
                            fast_eligible = false;
                            break;
                        }
                    } else {
                        let words =
                            crate::closed_loop_buffers::pack_dendritic_and_vnext_plan_words(
                                &slot.ranges,
                                slot.brain_slot.record().neuron_count,
                                v11.dendritic_branches(),
                                v11.vnext_config(),
                                v11.vnext_sparse_edges(),
                            )
                            .map_err(map_gpu_contract_error)?;
                        packed_words = Some(words);
                        packed_key = Some(key);
                    }
                }
                fast_slots.push((handle, slot.ranges.clone(), v11, branch_changed));
            }
            if fast_eligible {
                if let Some(words) = packed_words {
                    use wgpu::util::DeviceExt;
                    let contents = bytemuck::cast_slice(&words);
                    let byte_len = contents.len() as u64;
                    if byte_len > 0 {
                        self.ensure_workbench_staging_headroom(byte_len)?;
                        let source =
                            self.device
                                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                    label: Some("workbench-dendritic-plan-shared"),
                                    contents,
                                    usage: wgpu::BufferUsages::COPY_SRC,
                                });
                        let mut encoder =
                            self.device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("workbench-policy-broadcast"),
                                });
                        for (handle, ranges, _, branch_changed) in &fast_slots {
                            if *branch_changed {
                                let bucket = self.class_buckets[&handle.class_id.raw()]
                                    .bucket_for_handle(*handle)?;
                                bucket
                                    .buffers
                                    .record_dendritic_plan_slice_upload(
                                        &mut encoder,
                                        ranges,
                                        &source,
                                        byte_len,
                                    )
                                    .map_err(map_gpu_contract_error)?;
                            }
                        }
                        let start = std::time::Instant::now();
                        self.submit_workbench_and_wait(encoder)?;
                        if let Some(state) = self.workbench.as_mut() {
                            state.telemetry.policy_broadcast_queue_submits += 1;
                            record_elapsed(&mut state.telemetry, start);
                        }
                    }
                }
                let mut updated = Vec::with_capacity(handles.len());
                for (handle, _, v11, branch_changed) in fast_slots {
                    if branch_changed {
                        let resident = self
                            .class_buckets
                            .get_mut(&handle.class_id.raw())
                            .expect("validated class")
                            .resident_mut(handle)
                            .expect("validated clone");
                        resident.v11 = v11;
                        resident.training_phenotype = None;
                    }
                    updated.push(handle);
                }
                return Ok(updated);
            }
        }
        let mut prepared = Vec::with_capacity(handles.len());
        let mut staging_bytes = 0_u64;
        for &handle in handles {
            self.validate_handle_backend(handle)?;
            let pool = self
                .class_buckets
                .get(&handle.class_id.raw())
                .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
            let bucket = pool.bucket_for_handle(handle)?;
            let slot = pool.resident(handle)?;
            if slot.pending_eligibility.is_some()
                || slot.pending_eligibility_record.is_some()
                || slot.v11.pending_lifetime_synapse().is_some()
                || self.sleep_jobs.values().any(|job| job.handle == handle)
                || transition.is_some_and(|t| t.previous_phenotype() != &slot.phenotype)
            {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
            let next_phenotype = transition.map_or(&slot.phenotype, |t| t.next_phenotype());
            let changed = transition.is_some();
            let mut v11 = slot.v11.clone();
            if let Some(branches) = branches {
                if branches.branches().len()
                    > usize::from(
                        next_phenotype
                            .cognitive_architecture()
                            .dendritic_branch_capacity(),
                    )
                {
                    return Err(ScaffoldContractError::InvalidSparseProjectionSchema.into());
                }
                v11.set_dendritic_branches(branches.clone())?;
            }
            if let Some(cfg) = vnext_config {
                v11.set_vnext_config(*cfg)?;
            }
            if let Some(edges) = vnext_sparse_edges {
                v11.set_vnext_sparse_edges(edges.to_vec())?;
            }
            let branch_changed = v11.dendritic_branches() != slot.v11.dendritic_branches()
                || v11.vnext_config() != slot.v11.vnext_config()
                || v11.vnext_sparse_edges() != slot.v11.vnext_sparse_edges();
            let before =
                compile_v11_slot_upload(&bucket.plan, &slot.brain_slot, &slot.phenotype, &slot.v11)
                    .map_err(map_gpu_contract_error)?;
            let weights =
                compile_v11_slot_upload(&bucket.plan, &slot.brain_slot, next_phenotype, &slot.v11)
                    .map_err(map_gpu_contract_error)?;
            let after =
                compile_v11_slot_upload(&bucket.plan, &slot.brain_slot, next_phenotype, &v11)
                    .map_err(map_gpu_contract_error)?;
            let mut guard = slot.learning_sequence_guard.clone();
            let activity = if changed {
                let span = before
                    .validate_weight_only_successor(&weights)
                    .map_err(map_gpu_contract_error)?;
                staging_bytes = staging_bytes.saturating_add(
                    span.len() as u64 * 4
                        + std::mem::size_of::<crate::GpuPhenotypeIdentityRecord>() as u64,
                );
                guard.rebind_phenotype(handle.phenotype_hash, next_phenotype.phenotype_hash())?;
                slot.last_activity
                    .as_ref()
                    .map(|activity| {
                        let capacity = capacity_for_gpu_class(handle.class_id)?;
                        let (throttle, work) =
                            activity.throttle.rebind_weight_only_policy_authority(
                                &activity.work,
                                &self.activity_policy,
                                &slot.phenotype,
                                next_phenotype,
                                capacity.execution(),
                            )?;
                        Ok::<_, ScaffoldContractError>(ResidentActivity { throttle, work })
                    })
                    .transpose()?
            } else {
                slot.last_activity
                    .as_ref()
                    .map(|activity| ResidentActivity {
                        throttle: activity.throttle.clone(),
                        work: activity.work.clone(),
                    })
            };
            if branch_changed {
                let span =
                    GpuFixedClassArenaBuffers::validate_dendritic_successor(&weights, &after)
                        .map_err(map_gpu_contract_error)?;
                staging_bytes = staging_bytes.saturating_add(span.len() as u64 * 4);
            }
            prepared.push((
                handle,
                next_phenotype.clone(),
                v11,
                before,
                weights,
                after,
                guard,
                activity,
                branch_changed,
            ));
        }
        self.ensure_workbench_staging_headroom(staging_bytes)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("workbench-policy-broadcast"),
            });
        let mut staging = Vec::new();
        for (handle, _, _, before, weights, after, _, _, branch_changed) in &prepared {
            let bucket = self.class_buckets[&handle.class_id.raw()].bucket_for_handle(*handle)?;
            if transition.is_some() {
                bucket
                    .buffers
                    .record_weight_only_policy_upload(
                        &self.device,
                        &mut encoder,
                        before,
                        weights,
                        &mut staging,
                    )
                    .map_err(map_gpu_contract_error)?;
            }
            if *branch_changed {
                bucket
                    .buffers
                    .record_dendritic_plan_upload(
                        &self.device,
                        &mut encoder,
                        weights,
                        after,
                        &mut staging,
                    )
                    .map_err(map_gpu_contract_error)?;
            }
        }
        if !staging.is_empty() {
            let start = std::time::Instant::now();
            self.submit_workbench_and_wait(encoder)?;
            if let Some(state) = self.workbench.as_mut() {
                state.telemetry.policy_broadcast_queue_submits += 1;
                record_elapsed(&mut state.telemetry, start);
            }
        }
        let mut updated = Vec::with_capacity(handles.len());
        for (handle, phenotype, v11, _, _, after, guard, activity, _) in prepared {
            let resident = self
                .class_buckets
                .get_mut(&handle.class_id.raw())
                .expect("validated class")
                .resident_mut(handle)
                .expect("validated clone");
            let next = GpuBrainHandle {
                phenotype_hash: phenotype.phenotype_hash(),
                ..handle
            };
            resident.ownership.phenotype_hash = next.phenotype_hash;
            resident.cached_factorized_motor_channels = phenotype
                .candidate_decoder()
                .factorized_motor_channels(&phenotype)
                .ok();
            resident.phenotype = phenotype;
            resident.brain_slot = after.brain_slot().clone();
            resident.ranges = after.ranges().clone();
            resident.v11 = v11;
            resident.training_phenotype = None;
            resident.learning_sequence_guard = guard;
            resident.last_activity = activity;
            if self.workbench.is_none() {
                self.organisms.insert(next.organism_id.raw(), next);
            }
            updated.push(next);
        }
        Ok(updated)
    }

    fn submit_workbench_and_wait(
        &mut self,
        encoder: wgpu::CommandEncoder,
    ) -> Result<(), WorkbenchGpuError> {
        let submission = self.queue.submit(Some(encoder.finish()));
        if self
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .is_err()
            || self.device_lost.load(Ordering::Acquire)
        {
            self.mark_device_lost();
            return Err(WorkbenchGpuError::BackendLost(
                ScaffoldContractError::NeuralBackendUnavailable,
            ));
        }
        Ok(())
    }

    fn ensure_workbench_staging_headroom(&self, bytes: u64) -> Result<(), WorkbenchGpuError> {
        if self.workbench.as_ref().is_some_and(|state| {
            self.admission
                .physical_allocated_bytes
                .saturating_add(state.cached_vram_bytes.load(Ordering::Acquire))
                .saturating_add(bytes)
                > self.runtime_budget.physical_allocation_ceiling_bytes
        }) {
            return Err(WorkbenchGpuError::CapacityExceeded(
                "resident arenas leave insufficient staging space".into(),
            ));
        }
        Ok(())
    }

    pub fn bind_workbench_learning_development(
        &mut self,
        handle: GpuBrainHandle,
        development: &alife_core::DevelopmentState,
        parameters: &alife_core::PlasticityGenomeParameters,
    ) -> Result<(), WorkbenchGpuError> {
        self.clone_resident(handle)?;
        self.set_developmental_plasticity_internal(handle, development, parameters)?;
        Ok(())
    }

    pub fn prepare_workbench_world_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: Tick,
        development: &alife_core::DevelopmentState,
        parameters: &alife_core::PlasticityGenomeParameters,
    ) -> Result<(), WorkbenchGpuError> {
        self.clone_resident(handle)?;
        self.set_developmental_plasticity_internal(handle, development, parameters)?;
        self.advance_world_brain_atp_tick(handle, world_tick.raw(), Some(true))?;
        Ok(())
    }

    /// Uses the awake organism's biochemical work budget on a cloned slot.
    pub fn prepare_workbench_biochemical_tick(
        &mut self,
        handle: GpuBrainHandle,
        world_tick: Tick,
        development: &alife_core::DevelopmentState,
        parameters: &alife_core::PlasticityGenomeParameters,
        brain_atp: f32,
    ) -> Result<(), WorkbenchGpuError> {
        self.clone_resident(handle)?;
        self.set_developmental_plasticity_internal(handle, development, parameters)?;
        self.bind_canonical_brain_atp(handle, world_tick.raw(), brain_atp)?;
        Ok(())
    }

    pub fn tick_workbench_batch(
        &mut self,
        rows: &[WorkbenchTickInput<'_>],
        pressure: WorkbenchPressureControl,
    ) -> Result<Vec<(GpuClosedLoopTick, WorkbenchRowToken)>, WorkbenchGpuError> {
        let handles: Vec<_> = rows.iter().map(|row| row.tick_input.handle).collect();
        self.checked_workbench_slots(&handles, true)?;
        let state = self.workbench_ready()?;
        self.ensure_workbench_staging_headroom(
            state.reserved_staging_bytes / state.admitted_slots as u64 * rows.len() as u64,
        )?;
        let mut inputs = Vec::with_capacity(rows.len());
        let mut sampling = Vec::with_capacity(rows.len());
        for row in rows {
            let input = row.tick_input;
            let (phenotype_hash, cached_receptors) = {
                let resident = self.clone_resident(input.handle)?;
                row.sampling.validate()?;
                if row.sampling.demonstrator.is_some()
                    || row.sampling.counter.checked_add(1).is_none()
                    || row.expected_sequence_id.raw() == 0
                    || input.frame.tick().raw().checked_add(1)
                        != Some(row.expected_outcome_tick.raw())
                    || row.neural_receptors.source_tick != input.frame.tick()
                {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
                }
                let hash = resident.phenotype.phenotype_hash().0;
                let cached = self
                    .workbench
                    .as_ref()
                    .and_then(|wb| wb.neural_receptor_cache.get(&hash).copied());
                (hash, cached)
            };
            let receptors = match cached_receptors {
                Some(receptors) => receptors,
                None => {
                    let compiled = {
                        let resident = self.clone_resident(input.handle)?;
                        NeuralReceptorPhenotype::compile(&resident.phenotype)?
                    };
                    if let Some(wb) = self.workbench.as_mut() {
                        wb.neural_receptor_cache.insert(phenotype_hash, compiled);
                    }
                    compiled
                }
            };
            let effects = NeuralReceptorEffects::from_frame(row.neural_receptors, &receptors)?;
            if input
                .memory_upload
                .neural_receptor_effects
                .is_none_or(|uploaded| !effects_equal(&uploaded, &effects))
            {
                return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
            }
            inputs.push(GpuRuntimeTickInput {
                handle: input.handle,
                frame: input.frame,
                memory_upload: Some(input.memory_upload),
            });
            sampling.push(row.sampling);
        }
        self.workbench_pressure = Some(pressure);
        let start = std::time::Instant::now();
        let result =
            self.tick_inputs_with_selector_diagnostic_capture(&inputs, None, None, Some(&sampling));
        self.workbench_pressure = None;
        let ticks = result.map_err(|e| self.workbench_error(e))?;
        let mut results = Vec::with_capacity(ticks.len());
        let state = self.workbench.as_mut().expect("workbench validated");
        state.telemetry.inference_queue_submits += 1;
        record_elapsed(&mut state.telemetry, start);
        for handle in &handles {
            state.pristine.remove(&handle.generation);
        }
        for (tick, row) in ticks.into_iter().zip(rows) {
            let handle = row.tick_input.handle;
            let Some(pending) = self.clone_resident(handle)?.pending_eligibility else {
                self.mark_device_lost();
                return Err(WorkbenchGpuError::BackendLost(
                    ScaffoldContractError::LearningEvidenceMismatch,
                ));
            };
            results.push((
                tick,
                WorkbenchRowToken {
                    handle,
                    pending,
                    receptors: row.neural_receptors.clone(),
                    room_index: row.room_index,
                    eval_revision: row.eval_revision,
                    sequence_id: row.expected_sequence_id,
                    outcome_tick: row.expected_outcome_tick,
                },
            ));
        }
        Ok(results)
    }

    pub fn bind_workbench_sealed_outcome(
        &self,
        token: WorkbenchRowToken,
        room_index: usize,
        handle: GpuBrainHandle,
        patch: ExperiencePatch,
    ) -> Result<WorkbenchOutcomeBinding, WorkbenchGpuError> {
        let slot = self.clone_resident(handle)?;
        if token.handle != handle
            || token.room_index != room_index
            || slot.pending_eligibility != Some(token.pending)
            || patch.decision().workbench_row_seal() != Some(token.row_seal())
            || patch.header().sequence_id != token.sequence_id
            || patch.outcome().outcome_tick != token.outcome_tick
            || patch.header().world_tick != token.pending.identity().originating_tick()
        {
            return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
        }
        let digest = workbench_bound_digest(&token, &patch)?;
        Ok(WorkbenchOutcomeBinding {
            token,
            patch,
            digest,
        })
    }

    pub fn apply_workbench_outcome_batch(
        &mut self,
        outcomes: Vec<WorkbenchOutcomeBinding>,
        plasticity: WorkbenchPlasticity,
    ) -> Result<Vec<GpuAuthorityReceiptV1>, WorkbenchGpuError> {
        let handles: Vec<_> = outcomes
            .iter()
            .map(|outcome| outcome.token.handle)
            .collect();
        self.checked_workbench_slots(&handles, false)?;
        if outcomes.is_empty() {
            return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
        }
        for outcome in &outcomes {
            let slot = self.clone_resident(outcome.token.handle)?;
            if slot.pending_eligibility != Some(outcome.token.pending)
                || slot.transaction_generation.checked_add(1).is_none()
            {
                return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
            }
        }
        let start = std::time::Instant::now();
        let learned = match plasticity {
            WorkbenchPlasticity::Active => {
                let rows: Vec<_> = outcomes
                    .iter()
                    .map(|outcome| {
                        (
                            outcome.token.handle,
                            &outcome.patch,
                            &outcome.token.receptors,
                        )
                    })
                    .collect();
                Some(
                    self.apply_sealed_outcome_batch_internal_with_trust(&rows, true)
                        .map_err(|e| self.workbench_error(e))?,
                )
            }
            WorkbenchPlasticity::Frozen => {
                for (index, outcome) in outcomes.iter().enumerate() {
                    let handle = outcome.token.handle;
                    #[cfg(feature = "gpu-tests")]
                    if self
                        .workbench
                        .as_ref()
                        .and_then(|state| state.reject_discard)
                        == Some(handle.generation)
                    {
                        self.workbench
                            .as_mut()
                            .expect("validated workbench")
                            .reject_discard = None;
                        if index > 0 {
                            self.mark_device_lost();
                        }
                        return Err(
                            self.workbench_error(ScaffoldContractError::LearningEvidenceMismatch)
                        );
                    }
                    let result = self.discard_pending_eligibility_internal(
                        handle,
                        outcome.token.pending.identity(),
                    );
                    if let Err(error) = result {
                        if index > 0 {
                            self.mark_device_lost();
                        }
                        return Err(self.workbench_error(error));
                    }
                }
                self.workbench
                    .as_mut()
                    .expect("validated workbench")
                    .telemetry
                    .eligibility_discard_queue_submits += outcomes.len() as u64;
                None
            }
        };
        record_elapsed(
            &mut self
                .workbench
                .as_mut()
                .expect("validated workbench")
                .telemetry,
            start,
        );
        outcomes
            .into_iter()
            .enumerate()
            .map(|(index, outcome)| {
                let token = outcome.token;
                let transaction = self.clone_resident(token.handle)?.transaction_generation;
                let receipt = if let Some(learned) = &learned {
                    GpuAuthorityReceiptV1::from_backend_validated(
                        token.handle,
                        &token.pending,
                        Some(&learned[index]),
                        transaction,
                        self.hardware.generation,
                        token.sequence_id,
                        token.outcome_tick,
                        outcome.digest,
                    )
                } else {
                    GpuAuthorityReceiptV1::from_backend_discard_validated(
                        token.handle,
                        &token.pending,
                        transaction,
                        self.hardware.generation,
                        token.sequence_id,
                        token.outcome_tick,
                        outcome.digest,
                    )
                };
                receipt.map_err(|error| {
                    self.mark_device_lost();
                    WorkbenchGpuError::BackendLost(error)
                })
            })
            .collect()
    }
}

fn wave_allocation(
    profile: GpuRuntimeProfile,
    budget: &GpuRuntimeBudget,
    count: usize,
) -> Result<u64, WorkbenchGpuError> {
    if count == 0 || count > profile.max_hot_brains as usize {
        return Err(WorkbenchGpuError::CapacityExceeded(
            "invalid wave size".into(),
        ));
    }
    let plan = |slots| {
        GpuFixedClassArenaPlan::new(
            BrainCapacityClass::n2048(),
            slots,
            budget.physical_allocation_ceiling_bytes,
        )
        .map_err(|_| WorkbenchGpuError::CapacityExceeded("arena exceeds device limits".into()))
    };
    // One full slot allocation bounds every per-row mutable, inference, and
    // immutable staging envelope, including identity plus branch uploads.
    let one = plan(1)?;
    let logical = one
        .slot_allocation_receipt()
        .map_err(map_gpu_contract_error)?
        .logical_slot_commit_bytes;
    let reserved = one.aggregate_resident_bytes().saturating_mul(count as u64);
    let chunk = u32::from(profile.growth_chunk_slots);
    let arena = plan(chunk)?
        .aggregate_resident_bytes()
        .saturating_mul(count.div_ceil(chunk as usize) as u64);
    if arena.saturating_add(reserved) > budget.physical_allocation_ceiling_bytes
        || logical.saturating_mul(count as u64) > budget.logical_neural_heap_budget_bytes
    {
        return Err(WorkbenchGpuError::CapacityExceeded(
            "arena and staging exceed the device budget".into(),
        ));
    }
    Ok(reserved)
}

fn record_elapsed(telemetry: &mut WorkbenchSubmissionTelemetry, start: std::time::Instant) {
    telemetry.gpu_wall_ns = telemetry
        .gpu_wall_ns
        .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
}

fn portable_activity(
    tick: Tick,
    snapshot: GpuActivityRuntimeSnapshot,
) -> Result<GpuActivityRestoreInput, ScaffoldContractError> {
    let record = match (snapshot.pressure, snapshot.throttle, snapshot.work) {
        (Some(pressure), Some(throttle), Some(work)) => Some(GpuPortableActivityRestoreRecord {
            policy_version: throttle.policy_version,
            policy_digest: throttle.policy_digest,
            organism_id_raw: pressure.organism_id_raw,
            class_id_raw: pressure.class_id_raw,
            tick: pressure.tick,
            sequence_cursor: pressure.sequence_cursor,
            dispatch_generation: pressure.dispatch_generation,
            frame_digest: pressure.frame_digest,
            source_dispatch_generation: pressure.source_dispatch_generation,
            source_frame_digest: pressure.source_frame_digest,
            completed_gpu_time_ns: pressure.completed_gpu_time_ns,
            queue_depth: pressure.queue_depth,
            logical_heap_pressure_q16: pressure.logical_heap_pressure_q16,
            brain_atp_fraction_q16: pressure.brain_atp_fraction_q16,
            level: throttle.level,
            microsteps: throttle.microsteps,
            enabled_route_ids: throttle.enabled_route_ids,
            route_schedule_digest: throttle.route_schedule_digest,
            work: work.counters,
            neural_cost_q24: work.neural_cost_q24,
            atp_before_q16: work.atp_before_q16,
            atp_debit_q16: work.atp_debit_q16,
            atp_after_q16: work.atp_after_q16,
        }),
        (None, None, None) => None,
        _ => return Err(ScaffoldContractError::BrainActivitySequenceMismatch),
    };
    Ok(GpuActivityRestoreInput {
        record,
        checkpoint_tick: tick.raw(),
        next_sequence_cursor: snapshot.next_sequence_cursor,
        next_completed_gpu_time_ns: snapshot.next_completed_gpu_time_ns,
        brain_atp_q16: snapshot.brain_atp_q16,
        last_world_atp_tick: snapshot.last_world_atp_tick,
    })
}

fn effects_equal(a: &NeuralReceptorEffects, b: &NeuralReceptorEffects) -> bool {
    let bits = |v: &NeuralReceptorEffects| {
        [
            v.interoceptive_gain,
            v.regional_excitability,
            v.projection_gain,
            v.local_threshold_shift,
            v.attention_gain,
            v.plasticity_appetitive,
            v.plasticity_aversive,
            v.structural_growth_gate,
            v.sleep_gate,
            v.consolidation_gate,
        ]
        .map(f32::to_bits)
    };
    a.source_tick == b.source_tick
        && a.source_chemistry_version == b.source_chemistry_version
        && bits(a) == bits(b)
}

fn workbench_bound_digest(
    token: &WorkbenchRowToken,
    patch: &ExperiencePatch,
) -> Result<[u64; 4], ScaffoldContractError> {
    let identity = token.pending.identity();
    let packet = OutcomeCreditPacket::from_sealed_patch_runtime(patch)?
        .with_biochemical_receptors(&token.receptors)?;
    let mut credit = GpuOutcomeCreditRecord::try_from(&packet)?;
    pack_outcome_joint_selection(&mut credit, identity, patch)?;
    if identity.phenotype_hash() != packet.phenotype_hash()
        || identity.dispatch_generation() != packet.dispatch_generation()
        || identity.active_activation_side() != packet.active_activation_side()
        || identity.frame_digest() != packet.frame_digest()
        || token.handle.organism_id() != packet.organism_id()
        || identity.candidate_index() != packet.selected_candidate()
        || identity.action_id() != packet.selected_action()
        || identity.action_family() != packet.selected_family()
        || identity.candidate_feature_digest() != packet.candidate_feature_digest()
    {
        return Err(ScaffoldContractError::LearningEvidenceMismatch);
    }
    let mut digest = CanonicalDigestBuilder::new(b"alife.workbench-owned-outcome.v1");
    digest.write_u64(token.handle.backend_instance_id.get());
    digest.write_u32(token.handle.generation);
    for value in patch.causal_digest_runtime()? {
        digest.write_u64(value);
    }
    for &word in credit.words() {
        digest.write_u32(word);
    }
    Ok(digest.finish256())
}

//! Isolated duplicate-organism residency for research calibration.
mod snapshots;
use super::*;
use crate::{GpuBrainCheckpointSnapshot, GpuBrainRestoreRequest, GpuTrainingSamplingConfig, GpuV11SparseEdge};
use alife_core::{
    ContractResult, ExperienceSequenceId, N2048LivePolicyTransition, NeuralReceptorEffects, NeuralReceptorPhenotype,
    Tick, VNextNeuralConfig, WorkbenchDecisionRowSeal,
};
pub use snapshots::*;
use std::num::NonZeroU32;
use wgpu::util::DeviceExt;

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum WorkbenchGpuError {
    #[error("workbench capacity: {0}")]
    CapacityExceeded(String),
    #[error("{0}")]
    Recoverable(#[from] ContractError),
    #[error("workbench backend lost: {0}")]
    BackendLost(ContractError),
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
            handle_generation: NonZeroU32::new(self.handle.generation).expect("admitted generation"),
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

type PreparedDendriticGroup = (Option<Vec<u32>>, Vec<(GpuBrainHandle, GpuFixedSlotRanges, GpuV11CausalState, bool)>);

fn slot_quiescent(slot: &ResidentBrainSlot) -> bool {
    slot.pending_eligibility.is_none()
        && slot.pending_eligibility_record.is_none()
        && slot.v11.pending_lifetime_synapse().is_none()
}

fn apply_v11_updates(
    slot: &ResidentBrainSlot,
    target_phenotype: &BrainPhenotype,
    branches: Option<&DendriticBranchSet>,
    vnext_config: Option<&VNextNeuralConfig>,
    vnext_sparse_edges: Option<&[GpuV11SparseEdge]>,
) -> Result<(GpuV11CausalState, bool), WorkbenchGpuError> {
    let mut v11 = slot.v11.clone();
    if let Some(branches) = branches {
        bail_if!(
            branches.branches().len()
                > usize::from(target_phenotype.cognitive_architecture().dendritic_branch_capacity()),
            ContractError::InvalidSparseProjectionSchema.into()
        );
        v11.set_dendritic_branches(branches.clone())?;
    }
    if let Some(cfg) = vnext_config {
        v11.set_vnext_config(*cfg)?;
    }
    if let Some(edges) = vnext_sparse_edges {
        v11.set_vnext_sparse_edges(edges.to_vec())?;
    }
    let changed = v11.dendritic_branches() != slot.v11.dendritic_branches()
        || v11.vnext_config() != slot.v11.vnext_config()
        || v11.vnext_sparse_edges() != slot.v11.vnext_sparse_edges();
    Ok((v11, changed))
}

impl GpuClosedLoopBackend {
    pub fn preselect_required_adapter(profile: GpuRuntimeProfile) -> ContractResult<PreselectedGpuAdapter> {
        Self::preselect_workbench_adapter(profile, false, None)
    }

    #[cfg(feature = "gpu-tests")]
    pub fn preselect_software_vulkan_runtime_test_adapter(
        profile: GpuRuntimeProfile,
    ) -> ContractResult<PreselectedGpuAdapter> {
        Self::preselect_workbench_adapter(profile, true, None)
    }

    pub fn preselect_matching_adapter(
        profile: GpuRuntimeProfile,
        selector: &WorkbenchAdapterSelector,
    ) -> ContractResult<PreselectedGpuAdapter> {
        Self::preselect_workbench_adapter(profile, selector.software_runtime_test, Some(selector))
    }

    fn preselect_workbench_adapter(
        profile: GpuRuntimeProfile,
        software: bool,
        selector: Option<&WorkbenchAdapterSelector>,
    ) -> ContractResult<PreselectedGpuAdapter> {
        profile.validate_contract()?;
        let adapters: Vec<wgpu::Adapter> = if software {
            #[cfg(not(feature = "gpu-tests"))]
            return Err(ERR_UNAVAIL);
            #[cfg(feature = "gpu-tests")]
            {
                let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
                desc.backends = wgpu::Backends::VULKAN;
                pollster::block_on(wgpu::Instance::new(desc).enumerate_adapters(wgpu::Backends::VULKAN))
            }
        } else {
            WgpuDeviceFactory.request_adapters()?
        };
        let (features, limits) = (required_device_features(), required_device_limits());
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
            let budget = GpuRuntimeBudget::from_device(profile, features, &limits, preview.limits_digest)?;
            let selected = PreselectedGpuAdapter { adapter, preview, budget, software_runtime_test: software };
            if selector.is_none_or(|req| &selected.selector() == req) {
                return Ok(selected);
            }
        }
        Err(ERR_UNAVAIL)
    }

    pub fn new_production_from_preselected_adapter(
        selected: PreselectedGpuAdapter,
        profile: GpuRuntimeProfile,
    ) -> ContractResult<Self> {
        Self::open_preselected_adapter(selected, profile)
    }

    pub fn new_workbench_from_preselected_adapter(
        selected: PreselectedGpuAdapter,
        profile: GpuRuntimeProfile,
    ) -> ContractResult<Self> {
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
        });
        backend.set_workbench_admitted_wave_slots(1).map_err(|_| ERR_UNAVAIL)?;
        Ok(backend)
    }

    fn open_preselected_adapter(selected: PreselectedGpuAdapter, profile: GpuRuntimeProfile) -> ContractResult<Self> {
        profile.validate_contract()?;
        let features = required_device_features();
        let (device, queue) = WgpuDeviceFactory
            .request_device(&selected.adapter, &required_device_descriptor("alife-calibration-device"))?;
        let lost = Arc::new(AtomicBool::new(false));
        let marker = Arc::clone(&lost);
        device.set_device_lost_callback(move |_, _| marker.store(true, Ordering::Release));
        let hardware =
            build_hardware_receipt(&selected.adapter.get_info(), features, device.features(), &device.limits())?;
        let mut preview = selected.preview;
        preview.generation = hardware.generation;
        bail_if!(hardware != preview, ERR_UNAVAIL);
        #[allow(unused_mut)]
        let mut backend = Self::from_required_gpu(
            RequiredGpuDevice { adapter: selected.adapter, device, queue, hardware, lost },
            profile,
        )?;
        #[cfg(feature = "gpu-tests")]
        {
            backend.offline_software_runtime_test = selected.software_runtime_test;
        }
        Ok(backend)
    }

    fn fail_workbench_lost<T>(&mut self, err: ContractError) -> Result<T, WorkbenchGpuError> {
        self.mark_device_lost();
        Err(WorkbenchGpuError::BackendLost(err))
    }

    fn wb_mut(&mut self) -> &mut WorkbenchResidency {
        self.workbench.as_mut().expect("validated workbench")
    }

    fn workbench_ready(&self) -> Result<&WorkbenchResidency, WorkbenchGpuError> {
        bail_if!(
            self.device_lost.load(Ordering::Acquire) || !matches!(self.state, GpuBackendState::Ready),
            WorkbenchGpuError::BackendLost(ERR_UNAVAIL)
        );
        self.workbench.as_ref().ok_or_else(|| ERR_OWN.into())
    }

    fn workbench_error(&self, error: ContractError) -> WorkbenchGpuError {
        if self.device_lost.load(Ordering::Acquire) || !matches!(self.state, GpuBackendState::Ready) {
            WorkbenchGpuError::BackendLost(error)
        } else {
            WorkbenchGpuError::Recoverable(error)
        }
    }

    fn clone_resident(&self, handle: GpuBrainHandle) -> Result<&ResidentBrainSlot, WorkbenchGpuError> {
        let workbench = self.workbench_ready()?;
        self.validate_handle_backend(handle)?;
        bail_if!(!workbench.clones.contains(&handle.generation), ERR_OWN.into());
        Ok(self.resident(handle)?)
    }

    fn checked_workbench_slots(&self, handles: &[GpuBrainHandle], quiescent: bool) -> Result<(), WorkbenchGpuError> {
        self.workbench_ready()?;
        let mut seen = BTreeSet::new();
        for &handle in handles {
            let slot = self.clone_resident(handle)?;
            bail_if!(!seen.insert(handle.generation) || (quiescent && !slot_quiescent(slot)), ERR_OWN.into());
        }
        Ok(())
    }

    fn workbench_exceeds_ceiling(&self, physical: u64, extra: u64) -> bool {
        self.workbench.as_ref().is_some_and(|s| {
            physical.saturating_add(extra).saturating_add(s.cached_vram_bytes.load(Ordering::Acquire))
                > self.runtime_budget.physical_allocation_ceiling_bytes
        })
    }

    pub fn preflight_workbench_wave_slots(
        selected: &PreselectedGpuAdapter,
        profile: GpuRuntimeProfile,
        requested: usize,
    ) -> Result<usize, WorkbenchGpuError> {
        (1..=requested)
            .rev()
            .find(|&count| wave_allocation(profile, &selected.budget, count).is_ok())
            .ok_or_else(|| WorkbenchGpuError::CapacityExceeded("no wave fits the adapter budget".into()))
    }

    pub fn set_workbench_admitted_wave_slots(&mut self, count: usize) -> Result<(), WorkbenchGpuError> {
        let current = self.workbench_ready()?;
        bail_if!(
            count < current.clones.len(),
            WorkbenchGpuError::CapacityExceeded("wave is smaller than the active clone population".into())
        );
        let reserved = wave_allocation(self.runtime_profile, &self.runtime_budget, count)?;
        bail_if!(
            self.workbench_exceeds_ceiling(self.admission.physical_allocated_bytes, reserved),
            WorkbenchGpuError::CapacityExceeded("live arena, cache and staging exceed the device budget".into())
        );
        let state = self.wb_mut();
        state.admitted_slots = count;
        state.reserved_staging_bytes = reserved;
        Ok(())
    }

    pub fn can_admit_workbench_scratch(&self, count: usize) -> Result<bool, WorkbenchGpuError> {
        let state = self.workbench_ready()?;
        if state.clones.len().saturating_add(count) > state.admitted_slots {
            return Ok(false);
        }
        let free: usize = self
            .class_buckets
            .get(&BrainCapacityClass::N2048_ID.raw())
            .map_or(0, |pool| pool.chunks.iter().map(|c| c.free_slots.len()).sum());
        let chunk_size = u32::from(self.runtime_profile.growth_chunk_slots);
        let chunks = count.saturating_sub(free).div_ceil(chunk_size as usize);
        let added = if chunks == 0 {
            0
        } else {
            GpuFixedClassArenaPlan::new(
                BrainCapacityClass::n2048(),
                chunk_size,
                self.runtime_budget.physical_allocation_ceiling_bytes,
            )
            .map_err(map_gpu_contract_error)?
            .aggregate_resident_bytes()
            .saturating_mul(chunks as u64)
        };
        Ok(self.check_workbench_chunk_growth(self.admission.physical_allocated_bytes.saturating_add(added)).is_ok())
    }

    pub fn workbench_submission_telemetry(&self) -> WorkbenchSubmissionTelemetry {
        self.workbench.as_ref().map_or(WorkbenchSubmissionTelemetry::default(), |s| s.telemetry)
    }

    pub(super) fn check_workbench_chunk_growth(&self, physical: u64) -> ContractResult<()> {
        let reserved = self.workbench.as_ref().map_or(0, |s| s.reserved_staging_bytes);
        alife_core::reject_if(self.workbench_exceeds_ceiling(physical, reserved), ERR_UNAVAIL)
    }

    pub fn capture_portable_typed_cut_from_production(
        &mut self,
        handle: GpuBrainHandle,
        tick: Tick,
    ) -> ContractResult<GpuTypedCutSnapshot> {
        self.require_production()?;
        self.capture_typed_cut(handle, tick)
    }

    pub fn capture_workbench_typed_cut(
        &mut self,
        handle: GpuBrainHandle,
        tick: Tick,
    ) -> Result<GpuTypedCutSnapshot, WorkbenchGpuError> {
        self.checked_workbench_slots(&[handle], true)?;
        let r = &self.clone_resident(handle)?.ranges;
        let headroom =
            r.mutable_state_words.len().max(r.immutable_plan_words.len() + r.immutable_weight_words.len()) as u64 * 4;
        self.ensure_workbench_staging_headroom(headroom)?;
        match self.capture_typed_cut(handle, tick) {
            Ok(cut) => Ok(cut),
            Err(err) => self.fail_workbench_lost(err),
        }
    }

    fn capture_typed_cut(&mut self, handle: GpuBrainHandle, tick: Tick) -> ContractResult<GpuTypedCutSnapshot> {
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        let slot = self.resident(handle)?;
        bail_if!(!slot_quiescent(slot) || !self.sleep_jobs.is_empty(), ERR_LEARN);
        let (phenotype, developmental_plasticity) = (slot.phenotype.clone(), slot.developmental_plasticity.clone());
        let activity = portable_activity(tick, self.snapshot_activity_state(handle)?)?;
        let topology = self.checkpoint_live_topology_internal(handle)?;
        let checkpoint = self.snapshot_brain_internal(handle, tick)?;
        Ok(GpuTypedCutSnapshot { phenotype, checkpoint, topology, activity, developmental_plasticity })
    }

    pub fn restore_workbench_clone_from_typed_cut(
        &mut self,
        cut: &GpuTypedCutSnapshot,
    ) -> Result<GpuBrainHandle, WorkbenchGpuError> {
        let state = self.workbench_ready()?;
        bail_if!(
            state.clones.len() >= state.admitted_slots,
            WorkbenchGpuError::CapacityExceeded("all admitted wave slots are occupied".into())
        );
        self.ensure_workbench_staging_headroom(state.reserved_staging_bytes / state.admitted_slots as u64)?;
        let generation = state.next_generation;
        let next_generation = generation.checked_add(1).ok_or(ERR_OWN)?;
        let parts = cut.checkpoint.clone().into_parts();
        GpuBrainRestoreRequest::try_new(cut.checkpoint.clone())?;
        bail_if!(
            cut.phenotype.brain_class_id() != BrainCapacityClass::N2048_ID
                || parts.phenotype_hash != cut.phenotype.phenotype_hash()
                || cut.topology.phenotype_hash != parts.phenotype_hash
                || parts.pending_eligibility.is_some()
                || cut.topology.v11_checkpoint.pending_lifetime_synapse.is_some(),
            ERR_OWN.into()
        );
        let handle =
            self.insert_brain_inner(parts.organism_id, cut.phenotype.clone(), Some(generation)).map_err(|error| {
                match self.workbench_error(error) {
                    WorkbenchGpuError::Recoverable(ERR_UNAVAIL) => {
                        WorkbenchGpuError::CapacityExceeded("cannot allocate a clone arena".into())
                    }
                    other => other,
                }
            })?;
        let state = self.wb_mut();
        state.next_generation = next_generation;
        state.clones.insert(generation);
        let restore_res = (|| {
            self.restore_live_topology_checkpoint_internal(handle, &cut.topology)?;
            self.restore_brain_inner(handle, cut.checkpoint.clone().into_parts(), cut.checkpoint.canonical_digest())?;
            self.restore_activity_state_internal(handle, cut.activity.clone())?;
            self.resident_mut(handle)?.developmental_plasticity = cut.developmental_plasticity.clone();
            Ok(())
        })();
        if let Err(error) = restore_res {
            self.mark_device_lost();
            self.remove_workbench_clones_batch(&[handle])?;
            return Err(WorkbenchGpuError::BackendLost(error));
        }
        self.wb_mut().pristine.insert(generation);
        Ok(handle)
    }

    pub fn remove_workbench_clones_batch(&mut self, handles: &[GpuBrainHandle]) -> Result<(), WorkbenchGpuError> {
        self.checked_workbench_slots(handles, true)?;
        for &handle in handles {
            if let Err(error) = self.remove_brain_inner(handle, false) {
                return self.fail_workbench_lost(error);
            }
            let state = self.wb_mut();
            state.clones.remove(&handle.generation);
            state.pristine.remove(&handle.generation);
        }
        Ok(())
    }

    pub fn cleanup_failed_workbench_wave(&mut self, handles: &[GpuBrainHandle]) -> Result<(), WorkbenchGpuError> {
        self.checked_workbench_slots(handles, false)?;
        for &handle in handles {
            if let Some(pending) = self.clone_resident(handle)?.pending_eligibility {
                if let Err(error) = self.discard_pending_eligibility_internal(handle, pending.identity()) {
                    return self.fail_workbench_lost(error);
                }
            }
        }
        self.remove_workbench_clones_batch(handles)
    }

    pub fn install_workbench_policy_and_vnext_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        transition: Option<&N2048LivePolicyTransition>,
        branches: Option<&DendriticBranchSet>,
        vnext_config: Option<&VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[GpuV11SparseEdge]>,
    ) -> Result<Vec<GpuBrainHandle>, WorkbenchGpuError> {
        self.checked_workbench_slots(handles, true)?;
        bail_if!(handles.is_empty(), ERR_OWN.into());
        self.install_calibration_batch(handles, transition, branches, vnext_config, vnext_sparse_edges)
    }

    fn broadcast_dendritic_plan_groups(
        &mut self,
        label: &str,
        buf_label: &str,
        total_staging_bytes: u64,
        groups: Vec<PreparedDendriticGroup>,
    ) -> Result<(), WorkbenchGpuError> {
        self.ensure_workbench_staging_headroom(total_staging_bytes)?;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        let mut staging = Vec::new();
        for (packed_words, updates) in &groups {
            if let Some(words) = packed_words {
                let contents = bytemuck::cast_slice(words);
                if !contents.is_empty() {
                    let source = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(buf_label),
                        contents,
                        usage: wgpu::BufferUsages::COPY_SRC,
                    });
                    for (handle, ranges, _, changed) in updates {
                        if *changed {
                            self.bucket_for_handle(*handle)?
                                .buffers
                                .record_dendritic_plan_slice_upload(
                                    &mut encoder,
                                    ranges,
                                    &source,
                                    contents.len() as u64,
                                )
                                .map_err(map_gpu_contract_error)?;
                        }
                    }
                    staging.push(source);
                }
            }
        }
        if !staging.is_empty() {
            let start = Instant::now();
            self.submit_workbench_and_wait(encoder)?;
            if let Some(state) = self.workbench.as_mut() {
                state.telemetry.policy_broadcast_queue_submits += 1;
                record_elapsed(&mut state.telemetry, start);
            }
        }
        for (_, updates) in groups {
            for (handle, _, v11, changed) in updates {
                if changed {
                    let resident = self.resident_mut(handle).expect("validated clone");
                    resident.v11 = v11;
                    resident.training_phenotype = None;
                }
            }
        }
        Ok(())
    }

    fn prepare_dendritic_group(
        &self,
        handles: &[GpuBrainHandle],
        branches: Option<&DendriticBranchSet>,
        vnext_config: Option<&VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[GpuV11SparseEdge]>,
        force_changed: bool,
    ) -> Result<Option<PreparedDendriticGroup>, WorkbenchGpuError> {
        let mut updates = Vec::with_capacity(handles.len());
        let (mut packed_words, mut packed_key) = (None, None);
        for &handle in handles {
            self.validate_handle_backend(handle)?;
            let slot = self.resident(handle)?;
            bail_if!(!slot_quiescent(slot) || self.sleep_jobs.values().any(|j| j.handle == handle), ERR_OWN.into());
            if vnext_config.is_some_and(|c| c.kv_scratchpad_enabled != slot.v11.vnext_config().kv_scratchpad_enabled) {
                return if force_changed { Err(ERR_OWN.into()) } else { Ok(None) };
            }
            let (v11, diff) = apply_v11_updates(slot, &slot.phenotype, branches, vnext_config, vnext_sparse_edges)?;
            let changed = force_changed || diff;
            if changed {
                let l = &slot.ranges.layout;
                let key = (
                    slot.brain_slot.record().neuron_count,
                    l.dendritic_branch_words.end - l.dendritic_branch_words.start,
                    l.vnext_plan_words.end - l.vnext_plan_words.start,
                );
                if !force_changed && packed_key.is_some_and(|prev| prev != key) {
                    return Ok(None);
                }
                if packed_words.is_none() {
                    packed_words = Some(
                        crate::closed_loop_buffers::pack_dendritic_and_vnext_plan_words(
                            &slot.ranges,
                            slot.brain_slot.record().neuron_count,
                            v11.dendritic_branches(),
                            v11.vnext_config(),
                            v11.vnext_sparse_edges(),
                        )
                        .map_err(map_gpu_contract_error)?,
                    );
                    packed_key = Some(key);
                }
            }
            updates.push((handle, slot.ranges.clone(), v11, changed));
        }
        Ok(Some((packed_words, updates)))
    }

    /// Uploads distinct dendritic/vNext policies to disjoint workbench clone
    /// handle groups in a single GPU submission (used by `evaluate_population`).
    pub fn install_workbench_per_group_vnext_policies(
        &mut self,
        groups: &[(&[GpuBrainHandle], &DendriticBranchSet, &VNextNeuralConfig, &[GpuV11SparseEdge])],
    ) -> Result<(), WorkbenchGpuError> {
        let all_handles: Vec<_> = groups.iter().flat_map(|(h, _, _, _)| h.iter().copied()).collect();
        bail_if!(all_handles.is_empty(), ERR_OWN.into());
        self.checked_workbench_slots(&all_handles, true)?;
        self.ensure_ready().map_err(WorkbenchGpuError::BackendLost)?;
        let mut prepared = Vec::with_capacity(groups.len());
        let mut total_staging_bytes = 0_u64;
        for &(handles, branches, cfg, edges) in groups {
            if handles.is_empty() {
                continue;
            }
            let group = self
                .prepare_dendritic_group(handles, Some(branches), Some(cfg), Some(edges), true)?
                .expect("force_changed returns Some");
            if let Some(words) = &group.0 {
                total_staging_bytes = total_staging_bytes.saturating_add(words.len() as u64 * 4);
            }
            prepared.push(group);
        }
        self.broadcast_dendritic_plan_groups(
            "workbench-population-policy-broadcast",
            "workbench-dendritic-plan-group",
            total_staging_bytes,
            prepared,
        )
    }

    fn install_calibration_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        transition: Option<&N2048LivePolicyTransition>,
        branches: Option<&DendriticBranchSet>,
        vnext_config: Option<&VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[GpuV11SparseEdge]>,
    ) -> Result<Vec<GpuBrainHandle>, WorkbenchGpuError> {
        self.ensure_ready().map_err(WorkbenchGpuError::BackendLost)?;
        // Fast path: when no synapse weight transition occurs and KV scratchpad
        // residency does not toggle, pack the dendritic+vNext plan once and broadcast.
        if transition.is_none() {
            if let Some(group) =
                self.prepare_dendritic_group(handles, branches, vnext_config, vnext_sparse_edges, false)?
            {
                let bytes = group.0.as_ref().map_or(0, |w| w.len() as u64 * 4);
                self.broadcast_dendritic_plan_groups(
                    "workbench-policy-broadcast",
                    "workbench-dendritic-plan-shared",
                    bytes,
                    vec![group],
                )?;
                return Ok(handles.to_vec());
            }
        }
        let mut prepared = Vec::with_capacity(handles.len());
        let mut staging_bytes = 0_u64;
        for &handle in handles {
            self.validate_handle_backend(handle)?;
            let bucket = self.bucket_for_handle(handle)?;
            let slot = self.resident(handle)?;
            bail_if!(
                !slot_quiescent(slot)
                    || self.sleep_jobs.values().any(|j| j.handle == handle)
                    || transition.is_some_and(|t| t.previous_phenotype() != &slot.phenotype),
                ERR_OWN.into()
            );
            let next_phenotype = transition.map_or(&slot.phenotype, |t| t.next_phenotype());
            let (v11, branch_changed) =
                apply_v11_updates(slot, next_phenotype, branches, vnext_config, vnext_sparse_edges)?;
            let before = compile_v11_slot_upload(&bucket.plan, &slot.brain_slot, &slot.phenotype, &slot.v11)
                .map_err(map_gpu_contract_error)?;
            let weights = compile_v11_slot_upload(&bucket.plan, &slot.brain_slot, next_phenotype, &slot.v11)
                .map_err(map_gpu_contract_error)?;
            let after = compile_v11_slot_upload(&bucket.plan, &slot.brain_slot, next_phenotype, &v11)
                .map_err(map_gpu_contract_error)?;
            let mut guard = slot.learning_sequence_guard.clone();
            let activity = if transition.is_some() {
                let span = before.validate_weight_only_successor(&weights).map_err(map_gpu_contract_error)?;
                staging_bytes = staging_bytes.saturating_add(
                    span.len() as u64 * 4 + std::mem::size_of::<crate::GpuPhenotypeIdentityRecord>() as u64,
                );
                guard.rebind_phenotype(handle.phenotype_hash, next_phenotype.phenotype_hash())?;
                slot.last_activity
                    .as_ref()
                    .map(|a| {
                        let cap = capacity_for_gpu_class(handle.class_id)?;
                        let (throttle, work) = a.throttle.rebind_weight_only_policy_authority(
                            &a.work,
                            &self.activity_policy,
                            &slot.phenotype,
                            next_phenotype,
                            cap.execution(),
                        )?;
                        Ok::<_, ContractError>(ResidentActivity { throttle, work })
                    })
                    .transpose()?
            } else {
                slot.last_activity.clone()
            };
            if branch_changed {
                let span = GpuFixedClassArenaBuffers::validate_dendritic_successor(&weights, &after)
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
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("workbench-policy-broadcast") });
        let mut staging = Vec::new();
        for (handle, _, _, before, weights, after, _, _, branch_changed) in &prepared {
            let bucket = self.bucket_for_handle(*handle)?;
            if transition.is_some() {
                bucket
                    .buffers
                    .record_weight_only_policy_upload(&self.device, &mut encoder, before, weights, &mut staging)
                    .map_err(map_gpu_contract_error)?;
            }
            if *branch_changed {
                bucket
                    .buffers
                    .record_dendritic_plan_upload(&self.device, &mut encoder, weights, after, &mut staging)
                    .map_err(map_gpu_contract_error)?;
            }
        }
        if !staging.is_empty() {
            let start = Instant::now();
            self.submit_workbench_and_wait(encoder)?;
            if let Some(state) = self.workbench.as_mut() {
                state.telemetry.policy_broadcast_queue_submits += 1;
                record_elapsed(&mut state.telemetry, start);
            }
        }
        let mut updated = Vec::with_capacity(handles.len());
        for (handle, phenotype, v11, _, _, after, guard, activity, _) in prepared {
            let resident = self.resident_mut(handle).expect("validated clone");
            let next = GpuBrainHandle { phenotype_hash: phenotype.phenotype_hash(), ..handle };
            resident.ownership.phenotype_hash = next.phenotype_hash;
            resident.cached_factorized_motor_channels =
                phenotype.candidate_decoder().factorized_motor_channels(&phenotype).ok();
            resident.phenotype = phenotype;
            resident.brain_slot = after.brain_slot().clone();
            resident.ranges = after.ranges().clone();
            resident.v11 = v11;
            resident.training_phenotype = None;
            resident.learning_sequence_guard = guard;
            resident.last_activity = activity;
            updated.push(next);
        }
        Ok(updated)
    }

    fn submit_workbench_and_wait(&mut self, encoder: wgpu::CommandEncoder) -> Result<(), WorkbenchGpuError> {
        let submission = self.queue.submit(Some(encoder.finish()));
        if self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err()
            || self.device_lost.load(Ordering::Acquire)
        {
            return self.fail_workbench_lost(ERR_UNAVAIL);
        }
        Ok(())
    }

    fn ensure_workbench_staging_headroom(&self, bytes: u64) -> Result<(), WorkbenchGpuError> {
        bail_if!(
            self.workbench_exceeds_ceiling(self.admission.physical_allocated_bytes, bytes),
            WorkbenchGpuError::CapacityExceeded("resident arenas leave insufficient staging space".into())
        );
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
        self.bind_workbench_learning_development(handle, development, parameters)?;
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
        self.bind_workbench_learning_development(handle, development, parameters)?;
        self.bind_canonical_brain_atp(handle, world_tick.raw(), brain_atp)?;
        Ok(())
    }

    pub fn tick_workbench_batch(
        &mut self,
        rows: &[WorkbenchTickInput<'_>],
        pressure: WorkbenchPressureControl,
    ) -> Result<Vec<(GpuClosedLoopTick, WorkbenchRowToken)>, WorkbenchGpuError> {
        let handles: Vec<_> = rows.iter().map(|r| r.tick_input.handle).collect();
        self.checked_workbench_slots(&handles, true)?;
        let state = self.workbench_ready()?;
        self.ensure_workbench_staging_headroom(
            state.reserved_staging_bytes / state.admitted_slots as u64 * rows.len() as u64,
        )?;
        let (mut inputs, mut sampling) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        for row in rows {
            let input = row.tick_input;
            let (hash, cached) = {
                let resident = self.clone_resident(input.handle)?;
                row.sampling.validate()?;
                bail_if!(
                    row.sampling.demonstrator.is_some()
                        || row.sampling.counter.checked_add(1).is_none()
                        || row.expected_sequence_id.raw() == 0
                        || input.frame.tick().raw().checked_add(1) != Some(row.expected_outcome_tick.raw())
                        || row.neural_receptors.source_tick != input.frame.tick(),
                    ContractError::InvalidDecisionEvidence.into()
                );
                let hash = resident.phenotype.phenotype_hash().0;
                (hash, self.workbench.as_ref().and_then(|wb| wb.neural_receptor_cache.get(&hash).copied()))
            };
            let receptors = match cached {
                Some(r) => r,
                None => {
                    let compiled = NeuralReceptorPhenotype::compile(&self.clone_resident(input.handle)?.phenotype)?;
                    if let Some(wb) = self.workbench.as_mut() {
                        wb.neural_receptor_cache.insert(hash, compiled);
                    }
                    compiled
                }
            };
            let effects = NeuralReceptorEffects::from_frame(row.neural_receptors, &receptors)?;
            bail_if!(
                input.memory_upload.neural_receptor_effects.is_none_or(|up| !effects_equal(&up, &effects)),
                ContractError::InvalidDecisionEvidence.into()
            );
            inputs.push(GpuRuntimeTickInput {
                handle: input.handle,
                frame: input.frame,
                memory_upload: Some(input.memory_upload),
            });
            sampling.push(row.sampling);
        }
        self.workbench_pressure = Some(pressure);
        let start = Instant::now();
        let result = self.tick_inputs_batch(&inputs, Some(&sampling));
        self.workbench_pressure = None;
        let ticks = result.map_err(|e| self.workbench_error(e))?;
        let state = self.wb_mut();
        state.telemetry.inference_queue_submits += 1;
        record_elapsed(&mut state.telemetry, start);
        for handle in &handles {
            state.pristine.remove(&handle.generation);
        }
        let mut results = Vec::with_capacity(ticks.len());
        for (tick, row) in ticks.into_iter().zip(rows) {
            let handle = row.tick_input.handle;
            let Some(pending) = self.clone_resident(handle)?.pending_eligibility else {
                return self.fail_workbench_lost(ERR_LEARN);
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
        bail_if!(
            token.handle != handle
                || token.room_index != room_index
                || slot.pending_eligibility != Some(token.pending)
                || patch.decision().workbench_row_seal() != Some(token.row_seal())
                || patch.header().sequence_id != token.sequence_id
                || patch.outcome().outcome_tick != token.outcome_tick
                || patch.header().world_tick != token.pending.identity().originating_tick(),
            ERR_LEARN.into()
        );
        let digest = workbench_bound_digest(&token, &patch)?;
        Ok(WorkbenchOutcomeBinding { token, patch, digest })
    }

    pub fn apply_workbench_outcome_batch(
        &mut self,
        outcomes: Vec<WorkbenchOutcomeBinding>,
        plasticity: WorkbenchPlasticity,
    ) -> Result<Vec<GpuAuthorityReceiptV1>, WorkbenchGpuError> {
        let handles: Vec<_> = outcomes.iter().map(|o| o.token.handle).collect();
        self.checked_workbench_slots(&handles, false)?;
        bail_if!(outcomes.is_empty(), ERR_LEARN.into());
        for o in &outcomes {
            let slot = self.clone_resident(o.token.handle)?;
            bail_if!(
                slot.pending_eligibility != Some(o.token.pending)
                    || slot.banks.transaction_generation.checked_add(1).is_none(),
                ERR_LEARN.into()
            );
        }
        let start = Instant::now();
        let learned = match plasticity {
            WorkbenchPlasticity::Active => {
                let rows: Vec<_> = outcomes.iter().map(|o| (o.token.handle, &o.patch, &o.token.receptors)).collect();
                Some(
                    self.apply_sealed_outcome_batch_internal_with_trust(&rows, true)
                        .map_err(|e| self.workbench_error(e))?,
                )
            }
            WorkbenchPlasticity::Frozen => {
                for (index, o) in outcomes.iter().enumerate() {
                    if let Err(error) =
                        self.discard_pending_eligibility_internal(o.token.handle, o.token.pending.identity())
                    {
                        if index > 0 {
                            self.mark_device_lost();
                        }
                        return Err(self.workbench_error(error));
                    }
                }
                self.wb_mut().telemetry.eligibility_discard_queue_submits += outcomes.len() as u64;
                None
            }
        };
        record_elapsed(&mut self.wb_mut().telemetry, start);
        outcomes
            .into_iter()
            .enumerate()
            .map(|(i, o)| {
                let t = o.token;
                let tx = self.clone_resident(t.handle)?.banks.transaction_generation;
                let receipt = match &learned {
                    Some(l) => GpuAuthorityReceiptV1::from_backend_validated(
                        t.handle,
                        &t.pending,
                        Some(&l[i]),
                        tx,
                        self.hardware.generation,
                        t.sequence_id,
                        t.outcome_tick,
                        o.digest,
                    ),
                    None => GpuAuthorityReceiptV1::from_backend_discard_validated(
                        t.handle,
                        &t.pending,
                        tx,
                        self.hardware.generation,
                        t.sequence_id,
                        t.outcome_tick,
                        o.digest,
                    ),
                };
                match receipt {
                    Ok(r) => Ok(r),
                    Err(e) => self.fail_workbench_lost(e),
                }
            })
            .collect()
    }
}

fn wave_allocation(
    profile: GpuRuntimeProfile,
    budget: &GpuRuntimeBudget,
    count: usize,
) -> Result<u64, WorkbenchGpuError> {
    bail_if!(
        count == 0 || count > profile.max_hot_brains as usize,
        WorkbenchGpuError::CapacityExceeded("invalid wave size".into())
    );
    let plan = |slots| {
        GpuFixedClassArenaPlan::new(BrainCapacityClass::n2048(), slots, budget.physical_allocation_ceiling_bytes)
            .map_err(|_| WorkbenchGpuError::CapacityExceeded("arena exceeds device limits".into()))
    };
    let one = plan(1)?;
    let logical = one.slot_allocation_receipt().map_err(map_gpu_contract_error)?.logical_slot_commit_bytes;
    let reserved = one.aggregate_resident_bytes().saturating_mul(count as u64);
    let chunk = u32::from(profile.growth_chunk_slots);
    let arena = plan(chunk)?.aggregate_resident_bytes().saturating_mul(count.div_ceil(chunk as usize) as u64);
    bail_if!(
        arena.saturating_add(reserved) > budget.physical_allocation_ceiling_bytes
            || logical.saturating_mul(count as u64) > budget.logical_neural_heap_budget_bytes,
        WorkbenchGpuError::CapacityExceeded("arena and staging exceed the device budget".into())
    );
    Ok(reserved)
}

fn record_elapsed(telemetry: &mut WorkbenchSubmissionTelemetry, start: Instant) {
    telemetry.gpu_wall_ns =
        telemetry.gpu_wall_ns.saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
}

fn portable_activity(tick: Tick, snapshot: GpuActivityRuntimeSnapshot) -> ContractResult<GpuActivityRestoreInput> {
    let record = snapshot.portable_checkpoint()?;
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
    a.source_tick == b.source_tick && a.source_chemistry_version == b.source_chemistry_version && bits(a) == bits(b)
}

fn workbench_bound_digest(token: &WorkbenchRowToken, patch: &ExperiencePatch) -> ContractResult<[u64; 4]> {
    let id = token.pending.identity();
    let packet = OutcomeCreditPacket::from_sealed_patch_runtime(patch)?.with_biochemical_receptors(&token.receptors)?;
    let mut credit = GpuOutcomeCreditRecord::try_from(&packet)?;
    pack_outcome_joint_selection(&mut credit, id, patch)?;
    bail_if!(
        (
            id.phenotype_hash(),
            id.dispatch_generation(),
            id.active_activation_side(),
            id.frame_digest(),
            token.handle.organism_id(),
            id.candidate_index(),
            id.action_id(),
            id.action_family(),
            id.candidate_feature_digest(),
        ) != (
            packet.phenotype_hash(),
            packet.dispatch_generation(),
            packet.active_activation_side(),
            packet.frame_digest(),
            packet.organism_id(),
            packet.selected_candidate(),
            packet.selected_action(),
            packet.selected_family(),
            packet.candidate_feature_digest(),
        ),
        ERR_LEARN
    );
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

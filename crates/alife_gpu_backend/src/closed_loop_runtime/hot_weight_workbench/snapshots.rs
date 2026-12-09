//! Resident-owned mutable-word snapshots. Layout/identity stay resident.
use super::*;
use std::ops::Range;
use wgpu::util::DeviceExt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotCacheBacking {
    Vram,
    Host,
}

pub struct GpuSameSlotHotSnapshot {
    handle: GpuBrainHandle,
    ranges: GpuFixedSlotRanges,
    active_side: u8,
    state: RewindState,
    storage: SnapshotStorage,
}

impl GpuSameSlotHotSnapshot {
    /// Updates immutable dendritic/vNext policy metadata cached in the host
    /// rewind state without re-copying unchanged mutable VRAM state.
    pub fn update_v11_policy_in_place(
        &mut self,
        branches: Option<&DendriticBranchSet>,
        vnext_config: Option<&alife_core::VNextNeuralConfig>,
        vnext_sparse_edges: Option<&[GpuV11SparseEdge]>,
    ) -> Result<(), WorkbenchGpuError> {
        if let Some(cfg) = vnext_config {
            if cfg.kv_scratchpad_enabled != self.state.v11.vnext_config().kv_scratchpad_enabled {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
        }
        if let Some(branches) = branches {
            self.state.v11.set_dendritic_branches(branches.clone())?;
        }
        if let Some(cfg) = vnext_config {
            self.state.v11.set_vnext_config(*cfg)?;
        }
        if let Some(edges) = vnext_sparse_edges {
            self.state.v11.set_vnext_sparse_edges(edges.to_vec())?;
        }
        Ok(())
    }
}

pub struct WorkbenchActivation {
    pub active_side: u8,
    pub weight_bank: u8,
    pub weight_generation: u64,
    pub dispatch_generation: u64,
    pub values: Vec<f32>,
}

enum SnapshotStorage {
    Vram {
        buffer: wgpu::Buffer,
        _lease: VramLease,
    },
    Host(Vec<u32>),
}

struct VramLease {
    total: Arc<AtomicU64>,
    bytes: u64,
}
impl Drop for VramLease {
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

struct RewindState {
    active_eligibility_bank: u8,
    active_eligibility_generation: u64,
    inactive_eligibility_generation: u64,
    active_weight_bank: u8,
    active_weight_generation: u64,
    replay_journal_generation: u64,
    replay_journal_cursor: u32,
    replay_journal_event_count: u32,
    transaction_generation: u64,
    logical_dispatch_generation: u64,
    activity_sequence_cursor: u64,
    brain_atp_q16: u32,
    last_world_atp_tick: Option<u64>,
    last_completed_gpu_time_ns: u64,
    developmental_plasticity: crate::GpuDevelopmentalPlasticity,
    learning_sequence_guard: LearningSequenceGuard,
    v11: GpuV11CausalState,
    last_activity: Option<ResidentActivity>,
}

impl RewindState {
    fn capture(slot: &ResidentBrainSlot) -> Self {
        Self {
            active_eligibility_bank: slot.active_eligibility_bank,
            active_eligibility_generation: slot.active_eligibility_generation,
            inactive_eligibility_generation: slot.inactive_eligibility_generation,
            active_weight_bank: slot.active_weight_bank,
            active_weight_generation: slot.active_weight_generation,
            replay_journal_generation: slot.replay_journal_generation,
            replay_journal_cursor: slot.replay_journal_cursor,
            replay_journal_event_count: slot.replay_journal_event_count,
            transaction_generation: slot.transaction_generation,
            logical_dispatch_generation: slot.logical_dispatch_generation,
            activity_sequence_cursor: slot.activity_sequence_cursor,
            brain_atp_q16: slot.brain_atp_q16,
            last_world_atp_tick: slot.last_world_atp_tick,
            last_completed_gpu_time_ns: slot.last_completed_gpu_time_ns,
            developmental_plasticity: slot.developmental_plasticity.clone(),
            learning_sequence_guard: slot.learning_sequence_guard.clone(),
            v11: slot.v11.clone(),
            last_activity: slot.last_activity.clone(),
        }
    }

    fn restore(&self, slot: &mut ResidentBrainSlot) {
        slot.active_eligibility_bank = self.active_eligibility_bank;
        slot.active_eligibility_generation = self.active_eligibility_generation;
        slot.inactive_eligibility_generation = self.inactive_eligibility_generation;
        slot.active_weight_bank = self.active_weight_bank;
        slot.active_weight_generation = self.active_weight_generation;
        slot.replay_journal_generation = self.replay_journal_generation;
        slot.replay_journal_cursor = self.replay_journal_cursor;
        slot.replay_journal_event_count = self.replay_journal_event_count;
        slot.transaction_generation = self.transaction_generation;
        slot.logical_dispatch_generation = self.logical_dispatch_generation;
        slot.activity_sequence_cursor = self.activity_sequence_cursor;
        slot.brain_atp_q16 = self.brain_atp_q16;
        slot.last_world_atp_tick = self.last_world_atp_tick;
        slot.last_completed_gpu_time_ns = self.last_completed_gpu_time_ns;
        slot.developmental_plasticity = self.developmental_plasticity.clone();
        slot.learning_sequence_guard = self.learning_sequence_guard.clone();
        slot.v11 = self.v11.clone();
        slot.last_activity = self.last_activity.clone();
        slot.pending_eligibility = None;
        slot.pending_eligibility_record = None;
    }
}

impl GpuClosedLoopBackend {
    pub fn workbench_vram_cache_bytes(&self) -> u64 {
        self.workbench
            .as_ref()
            .map_or(0, |state| state.cached_vram_bytes.load(Ordering::Acquire))
    }

    pub fn capture_same_slot_hot_snapshots_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        backing: SnapshotCacheBacking,
        cap: u64,
    ) -> Result<Vec<GpuSameSlotHotSnapshot>, WorkbenchGpuError> {
        self.checked_workbench_slots(handles, true)?;
        if handles.is_empty() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        let workbench = self.workbench_ready()?;
        let mut prepared = Vec::with_capacity(handles.len());
        let mut total_bytes = 0_u64;
        for &handle in handles {
            if !workbench.pristine.contains(&handle.generation) {
                return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
            }
            let slot = self.clone_resident(handle)?;
            let bucket = self.class_buckets[&handle.class_id.raw()].bucket_for_handle(handle)?;
            let ranges = slot.ranges.clone();
            let active_side = bucket
                .pipelines
                .slot_active_side(handle.slot, handle.generation)
                .map_err(map_gpu_contract_error)?;
            total_bytes += ranges.mutable_state_words.len() as u64 * 4;
            prepared.push((handle, ranges, active_side, RewindState::capture(slot)));
        }
        let leases: Vec<_> = if backing == SnapshotCacheBacking::Vram {
            let available = self
                .runtime_budget
                .physical_allocation_ceiling_bytes
                .saturating_sub(
                    self.admission
                        .physical_allocated_bytes
                        .saturating_add(workbench.reserved_staging_bytes),
                )
                .min(cap);
            let total = &workbench.cached_vram_bytes;
            total
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                    used.checked_add(total_bytes)
                        .filter(|&next| next <= available)
                })
                .map_err(|_| {
                    WorkbenchGpuError::CapacityExceeded(
                        "VRAM snapshot cache leaves insufficient staging space".into(),
                    )
                })?;
            prepared
                .iter()
                .map(|(_, ranges, _, _)| VramLease {
                    total: Arc::clone(total),
                    bytes: ranges.mutable_state_words.len() as u64 * 4,
                })
                .collect()
        } else {
            self.ensure_workbench_staging_headroom(total_bytes)?;
            Vec::new()
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("workbench-snapshot"),
            });
        let usage = wgpu::BufferUsages::COPY_DST
            | match backing {
                SnapshotCacheBacking::Vram => wgpu::BufferUsages::COPY_SRC,
                SnapshotCacheBacking::Host => wgpu::BufferUsages::MAP_READ,
            };
        let mut copied = Vec::with_capacity(prepared.len());
        for (handle, ranges, side, state) in prepared {
            let range = &ranges.mutable_state_words;
            let size = range.len() as u64 * 4;
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("workbench-captured-slot"),
                size,
                usage,
                mapped_at_creation: false,
            });
            let bucket = self.class_buckets[&handle.class_id.raw()].bucket_for_handle(handle)?;
            encoder.copy_buffer_to_buffer(
                bucket.buffers.neural_buffers()[6],
                u64::from(range.start) * 4,
                &staging,
                0,
                size,
            );
            copied.push((handle, ranges, side, state, staging));
        }
        self.submit_workbench_and_wait(encoder)?;
        let mut leases = leases.into_iter();
        copied
            .into_iter()
            .map(|(handle, ranges, active_side, state, buffer)| {
                let storage = match backing {
                    SnapshotCacheBacking::Host => {
                        SnapshotStorage::Host(self.map_snapshot_words(&buffer)?)
                    }
                    SnapshotCacheBacking::Vram => SnapshotStorage::Vram {
                        buffer,
                        _lease: leases.next().expect("reserved each buffer"),
                    },
                };
                Ok(GpuSameSlotHotSnapshot {
                    handle,
                    ranges,
                    active_side,
                    state,
                    storage,
                })
            })
            .collect()
    }

    pub fn restore_same_slot_hot_snapshots_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        snapshots: &[&GpuSameSlotHotSnapshot],
    ) -> Result<(), WorkbenchGpuError> {
        self.checked_workbench_slots(handles, true)?;
        if snapshots.len() != handles.len() || handles.is_empty() {
            return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
        }
        let mut staged_bytes = 0_u64;
        for (&handle, snapshot) in handles.iter().zip(snapshots) {
            let resident = self.clone_resident(handle)?;
            if snapshot.handle != handle
                || snapshot.ranges != resident.ranges
                || snapshot.active_side > 1
            {
                return Err(ScaffoldContractError::BrainOwnershipMismatch.into());
            }
            let bucket = self.class_buckets[&handle.class_id.raw()].bucket_for_handle(handle)?;
            bucket
                .pipelines
                .slot_active_side(handle.slot, handle.generation)
                .map_err(map_gpu_contract_error)?;
            if let SnapshotStorage::Host(words) = &snapshot.storage {
                staged_bytes += words.len() as u64 * 4;
            }
        }
        self.ensure_workbench_staging_headroom(staged_bytes)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("workbench-rewind"),
            });
        let mut staging = Vec::new();
        for (&handle, snapshot) in handles.iter().zip(snapshots) {
            let source = match &snapshot.storage {
                SnapshotStorage::Host(words) => {
                    let buffer =
                        self.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("workbench-host-snapshot-staging"),
                                contents: bytemuck::cast_slice(words),
                                usage: wgpu::BufferUsages::COPY_SRC,
                            });
                    staging.push(buffer);
                    staging.last().expect("buffer staged")
                }
                SnapshotStorage::Vram { buffer, .. } => buffer,
            };
            let range = &snapshot.ranges.mutable_state_words;
            let bucket = self.class_buckets[&handle.class_id.raw()].bucket_for_handle(handle)?;
            encoder.copy_buffer_to_buffer(
                source,
                0,
                bucket.buffers.neural_buffers()[6],
                u64::from(range.start) * 4,
                range.len() as u64 * 4,
            );
        }
        let start = std::time::Instant::now();
        self.submit_workbench_and_wait(encoder)?;
        let telemetry = &mut self
            .workbench
            .as_mut()
            .expect("validated workbench")
            .telemetry;
        telemetry.rewind_queue_submits += 1;
        record_elapsed(telemetry, start);
        for (&handle, snapshot) in handles.iter().zip(snapshots) {
            let pool = self
                .class_buckets
                .get_mut(&handle.class_id.raw())
                .expect("validated pool");
            let bucket = pool.bucket_for_handle_mut(handle).expect("validated clone");
            if let Err(error) = bucket.pipelines.restore_slot_active_side(
                handle.slot,
                handle.generation,
                snapshot.active_side,
            ) {
                self.mark_device_lost();
                return Err(WorkbenchGpuError::BackendLost(map_gpu_contract_error(
                    error,
                )));
            }
            let resident = pool.resident_mut(handle).expect("validated clone");
            snapshot.state.restore(resident);
            self.workbench
                .as_mut()
                .expect("validated mode")
                .pristine
                .insert(handle.generation);
        }
        Ok(())
    }

    pub fn capture_slot_activations_batch(
        &mut self,
        tokens: &[&WorkbenchRowToken],
    ) -> Result<Vec<WorkbenchActivation>, WorkbenchGpuError> {
        let handles: Vec<_> = tokens.iter().map(|token| token.handle).collect();
        self.checked_workbench_slots(&handles, false)?;
        let mut metadata: Vec<(WorkbenchActivation, Range<u32>)> = Vec::with_capacity(tokens.len());
        let mut size = 0_u64;
        for token in tokens {
            let slot = self.clone_resident(token.handle)?;
            if slot.pending_eligibility != Some(token.pending) {
                return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
            }
            let side = token.pending.identity().active_activation_side();
            let start = if side == 0 {
                slot.ranges.layout.activation_a_words.start
            } else {
                slot.ranges.layout.activation_b_words.start
            };
            let end = start
                .checked_add(slot.phenotype.neuron_count())
                .ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
            size += u64::from(end - start) * 4;
            metadata.push((
                WorkbenchActivation {
                    active_side: side,
                    weight_bank: slot.active_weight_bank,
                    weight_generation: slot.active_weight_generation,
                    dispatch_generation: token.pending.identity().dispatch_generation(),
                    values: Vec::new(),
                },
                start..end,
            ));
        }
        self.ensure_workbench_staging_headroom(size)?;
        if size == 0 {
            return Ok(Vec::new());
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("workbench-activation-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("workbench-activation-capture"),
            });
        let mut offset = 0;
        for (&handle, (_, range)) in handles.iter().zip(&metadata) {
            let bucket = self.class_buckets[&handle.class_id.raw()].bucket_for_handle(handle)?;
            let bytes = range.len() as u64 * 4;
            encoder.copy_buffer_to_buffer(
                bucket.buffers.neural_buffers()[6],
                u64::from(range.start) * 4,
                &buffer,
                offset,
                bytes,
            );
            offset += bytes;
        }
        let start = std::time::Instant::now();
        self.submit_workbench_and_wait(encoder)?;
        let words = self.map_snapshot_words(&buffer)?;
        let telemetry = &mut self
            .workbench
            .as_mut()
            .expect("validated workbench")
            .telemetry;
        telemetry.activation_readback_queue_submits += 1;
        record_elapsed(telemetry, start);
        let mut words = words.into_iter();
        Ok(metadata
            .into_iter()
            .map(|(mut row, range)| {
                row.values = words
                    .by_ref()
                    .take(range.len())
                    .map(f32::from_bits)
                    .collect();
                row
            })
            .collect())
    }

    pub fn capture_slot_encoded_inputs_batch(
        &mut self,
        tokens: &[&WorkbenchRowToken],
    ) -> Result<Vec<Vec<f32>>, WorkbenchGpuError> {
        let handles: Vec<_> = tokens.iter().map(|token| token.handle).collect();
        self.checked_workbench_slots(&handles, false)?;
        let mut ranges = Vec::with_capacity(tokens.len());
        let mut size = 0_u64;
        for token in tokens {
            let slot = self.clone_resident(token.handle)?;
            if slot.pending_eligibility != Some(token.pending) {
                return Err(ScaffoldContractError::LearningEvidenceMismatch.into());
            }
            let start = slot.ranges.layout.encoded_input_words.start;
            let end = start
                .checked_add(slot.phenotype.neuron_count())
                .ok_or(ScaffoldContractError::GpuLayoutMismatch)?;
            size += u64::from(end - start) * 4;
            ranges.push(start..end);
        }
        self.ensure_workbench_staging_headroom(size)?;
        if size == 0 {
            return Ok(Vec::new());
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("workbench-encoded-inputs-readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("workbench-encoded-inputs-capture"),
            });
        let mut offset = 0;
        for (&handle, range) in handles.iter().zip(&ranges) {
            let bucket = self.class_buckets[&handle.class_id.raw()].bucket_for_handle(handle)?;
            let bytes = range.len() as u64 * 4;
            encoder.copy_buffer_to_buffer(
                bucket.buffers.neural_buffers()[6],
                u64::from(range.start) * 4,
                &buffer,
                offset,
                bytes,
            );
            offset += bytes;
        }
        let start = std::time::Instant::now();
        self.submit_workbench_and_wait(encoder)?;
        let words = self.map_snapshot_words(&buffer)?;
        let telemetry = &mut self
            .workbench
            .as_mut()
            .expect("validated workbench")
            .telemetry;
        telemetry.activation_readback_queue_submits += 1;
        record_elapsed(telemetry, start);
        let mut words = words.into_iter();
        Ok(ranges
            .into_iter()
            .map(|range| {
                words
                    .by_ref()
                    .take(range.len())
                    .map(f32::from_bits)
                    .collect()
            })
            .collect())
    }

    fn map_snapshot_words(&mut self, buffer: &wgpu::Buffer) -> Result<Vec<u32>, WorkbenchGpuError> {
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        if self
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .is_err()
            || !matches!(receiver.recv(), Ok(Ok(())))
            || self.device_lost.load(Ordering::Acquire)
        {
            self.mark_device_lost();
            return Err(WorkbenchGpuError::BackendLost(
                ScaffoldContractError::NeuralBackendUnavailable,
            ));
        }
        let mapped = buffer.slice(..).get_mapped_range();
        let words = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        buffer.unmap();
        Ok(words)
    }
}

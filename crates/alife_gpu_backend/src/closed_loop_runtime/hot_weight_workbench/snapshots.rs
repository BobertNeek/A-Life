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
        bail_if!(
            vnext_config
                .is_some_and(|c| c.kv_scratchpad_enabled != self.state.v11.vnext_config().kv_scratchpad_enabled),
            ERR_OWN.into()
        );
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
    Vram { buffer: wgpu::Buffer, _lease: VramLease },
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
    banks: ResidentLearningBanks,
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
    fn capture(s: &ResidentBrainSlot) -> Self {
        Self {
            banks: s.banks,
            logical_dispatch_generation: s.logical_dispatch_generation,
            activity_sequence_cursor: s.activity_sequence_cursor,
            brain_atp_q16: s.brain_atp_q16,
            last_world_atp_tick: s.last_world_atp_tick,
            last_completed_gpu_time_ns: s.last_completed_gpu_time_ns,
            developmental_plasticity: s.developmental_plasticity.clone(),
            learning_sequence_guard: s.learning_sequence_guard.clone(),
            v11: s.v11.clone(),
            last_activity: s.last_activity.clone(),
        }
    }

    fn restore(&self, s: &mut ResidentBrainSlot) {
        s.banks = self.banks;
        s.logical_dispatch_generation = self.logical_dispatch_generation;
        s.activity_sequence_cursor = self.activity_sequence_cursor;
        s.brain_atp_q16 = self.brain_atp_q16;
        s.last_world_atp_tick = self.last_world_atp_tick;
        s.last_completed_gpu_time_ns = self.last_completed_gpu_time_ns;
        s.developmental_plasticity = self.developmental_plasticity.clone();
        s.learning_sequence_guard = self.learning_sequence_guard.clone();
        s.v11 = self.v11.clone();
        s.last_activity = self.last_activity.clone();
        s.pending_eligibility = None;
        s.pending_eligibility_record = None;
    }
}

impl GpuClosedLoopBackend {
    pub fn workbench_vram_cache_bytes(&self) -> u64 {
        self.workbench.as_ref().map_or(0, |s| s.cached_vram_bytes.load(Ordering::Acquire))
    }

    pub fn capture_same_slot_hot_snapshots_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        backing: SnapshotCacheBacking,
        cap: u64,
    ) -> Result<Vec<GpuSameSlotHotSnapshot>, WorkbenchGpuError> {
        self.checked_workbench_slots(handles, true)?;
        bail_if!(handles.is_empty(), ERR_OWN.into());
        let workbench = self.workbench_ready()?;
        let mut prepared = Vec::with_capacity(handles.len());
        let mut total_bytes = 0_u64;
        for &handle in handles {
            bail_if!(!workbench.pristine.contains(&handle.generation), ERR_LEARN.into());
            let slot = self.clone_resident(handle)?;
            let bucket = self.bucket_for_handle(handle)?;
            let ranges = slot.ranges.clone();
            let side =
                bucket.pipelines.slot_active_side(handle.slot, handle.generation).map_err(map_gpu_contract_error)?;
            total_bytes += ranges.mutable_state_words.len() as u64 * 4;
            prepared.push((handle, ranges, side, RewindState::capture(slot)));
        }
        let leases: Vec<_> = if backing == SnapshotCacheBacking::Vram {
            let available = self
                .runtime_budget
                .physical_allocation_ceiling_bytes
                .saturating_sub(
                    self.admission.physical_allocated_bytes.saturating_add(workbench.reserved_staging_bytes),
                )
                .min(cap);
            let total = &workbench.cached_vram_bytes;
            total
                .try_update(Ordering::AcqRel, Ordering::Acquire, |u| {
                    u.checked_add(total_bytes).filter(|&n| n <= available)
                })
                .map_err(|_| {
                    WorkbenchGpuError::CapacityExceeded("VRAM snapshot cache leaves insufficient staging space".into())
                })?;
            prepared
                .iter()
                .map(|(_, r, _, _)| VramLease {
                    total: Arc::clone(total),
                    bytes: r.mutable_state_words.len() as u64 * 4,
                })
                .collect()
        } else {
            self.ensure_workbench_staging_headroom(total_bytes)?;
            Vec::new()
        };
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("workbench-snapshot") });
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
            let src = self.bucket_for_handle(handle)?.buffers.neural_buffers()[6];
            encoder.copy_buffer_to_buffer(src, u64::from(range.start) * 4, &staging, 0, size);
            copied.push((handle, ranges, side, state, staging));
        }
        self.submit_workbench_and_wait(encoder)?;
        let mut leases = leases.into_iter();
        copied
            .into_iter()
            .map(|(handle, ranges, active_side, state, buffer)| {
                let storage = match backing {
                    SnapshotCacheBacking::Host => SnapshotStorage::Host(self.map_snapshot_words(&buffer)?),
                    SnapshotCacheBacking::Vram => {
                        SnapshotStorage::Vram { buffer, _lease: leases.next().expect("reserved each buffer") }
                    }
                };
                Ok(GpuSameSlotHotSnapshot { handle, ranges, active_side, state, storage })
            })
            .collect()
    }

    pub fn restore_same_slot_hot_snapshots_batch(
        &mut self,
        handles: &[GpuBrainHandle],
        snapshots: &[&GpuSameSlotHotSnapshot],
    ) -> Result<(), WorkbenchGpuError> {
        self.checked_workbench_slots(handles, true)?;
        bail_if!(snapshots.len() != handles.len() || handles.is_empty(), ERR_OWN.into());
        let mut staged_bytes = 0_u64;
        for (&handle, snap) in handles.iter().zip(snapshots) {
            bail_if!(
                snap.handle != handle || snap.ranges != self.clone_resident(handle)?.ranges || snap.active_side > 1,
                ERR_OWN.into()
            );
            self.bucket_for_handle(handle)?
                .pipelines
                .slot_active_side(handle.slot, handle.generation)
                .map_err(map_gpu_contract_error)?;
            if let SnapshotStorage::Host(words) = &snap.storage {
                staged_bytes += words.len() as u64 * 4;
            }
        }
        self.ensure_workbench_staging_headroom(staged_bytes)?;
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("workbench-rewind") });
        let mut staging = Vec::new();
        for (&handle, snap) in handles.iter().zip(snapshots) {
            let source = match &snap.storage {
                SnapshotStorage::Host(words) => {
                    staging.push(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("workbench-host-snapshot-staging"),
                        contents: bytemuck::cast_slice(words),
                        usage: wgpu::BufferUsages::COPY_SRC,
                    }));
                    staging.last().expect("buffer staged")
                }
                SnapshotStorage::Vram { buffer, .. } => buffer,
            };
            let range = &snap.ranges.mutable_state_words;
            let dst = self.bucket_for_handle(handle)?.buffers.neural_buffers()[6];
            encoder.copy_buffer_to_buffer(source, 0, dst, u64::from(range.start) * 4, range.len() as u64 * 4);
        }
        let start = Instant::now();
        self.submit_workbench_and_wait(encoder)?;
        let telemetry = &mut self.workbench.as_mut().expect("validated workbench").telemetry;
        telemetry.rewind_queue_submits += 1;
        record_elapsed(telemetry, start);
        for (&handle, snap) in handles.iter().zip(snapshots) {
            if let Err(err) = self
                .bucket_for_handle_mut(handle)
                .expect("validated clone")
                .pipelines
                .restore_slot_active_side(handle.slot, handle.generation, snap.active_side)
            {
                return self.fail_workbench_lost(map_gpu_contract_error(err));
            }
            snap.state.restore(self.resident_mut(handle).expect("validated clone"));
            self.workbench.as_mut().expect("validated mode").pristine.insert(handle.generation);
        }
        Ok(())
    }

    fn read_slot_float_ranges<M>(
        &mut self,
        tokens: &[&WorkbenchRowToken],
        buf_label: &str,
        enc_label: &str,
        range_for: impl Fn(&ResidentBrainSlot, &WorkbenchRowToken) -> Result<(M, Range<u32>), WorkbenchGpuError>,
    ) -> Result<Vec<(M, Vec<f32>)>, WorkbenchGpuError> {
        let handles: Vec<_> = tokens.iter().map(|t| t.handle).collect();
        self.checked_workbench_slots(&handles, false)?;
        let mut meta = Vec::with_capacity(tokens.len());
        let mut size = 0_u64;
        for token in tokens {
            let slot = self.clone_resident(token.handle)?;
            bail_if!(slot.pending_eligibility != Some(token.pending), ERR_LEARN.into());
            let (m, range) = range_for(slot, token)?;
            size += u64::from(range.end - range.start) * 4;
            meta.push((m, range));
        }
        self.ensure_workbench_staging_headroom(size)?;
        if size == 0 {
            return Ok(Vec::new());
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(buf_label),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(enc_label) });
        let mut offset = 0;
        for (&handle, (_, range)) in handles.iter().zip(&meta) {
            let bytes = range.len() as u64 * 4;
            let src = self.bucket_for_handle(handle)?.buffers.neural_buffers()[6];
            encoder.copy_buffer_to_buffer(src, u64::from(range.start) * 4, &buffer, offset, bytes);
            offset += bytes;
        }
        let start = Instant::now();
        self.submit_workbench_and_wait(encoder)?;
        let words = self.map_snapshot_words(&buffer)?;
        let telemetry = &mut self.workbench.as_mut().expect("validated workbench").telemetry;
        telemetry.activation_readback_queue_submits += 1;
        record_elapsed(telemetry, start);
        let mut words = words.into_iter();
        Ok(meta
            .into_iter()
            .map(|(m, range)| (m, words.by_ref().take(range.len()).map(f32::from_bits).collect()))
            .collect())
    }

    pub fn capture_slot_activations_batch(
        &mut self,
        tokens: &[&WorkbenchRowToken],
    ) -> Result<Vec<WorkbenchActivation>, WorkbenchGpuError> {
        let rows = self.read_slot_float_ranges(
            tokens,
            "workbench-activation-readback",
            "workbench-activation-capture",
            |slot, token| {
                let side = token.pending.identity().active_activation_side();
                let start = if side == 0 {
                    slot.ranges.layout.activation_a_words.start
                } else {
                    slot.ranges.layout.activation_b_words.start
                };
                let end = start.checked_add(slot.phenotype.neuron_count()).ok_or(ContractError::GpuLayoutMismatch)?;
                Ok((
                    WorkbenchActivation {
                        active_side: side,
                        weight_bank: slot.banks.active_weight_bank,
                        weight_generation: slot.banks.active_weight_generation,
                        dispatch_generation: token.pending.identity().dispatch_generation(),
                        values: Vec::new(),
                    },
                    start..end,
                ))
            },
        )?;
        Ok(rows
            .into_iter()
            .map(|(mut row, values)| {
                row.values = values;
                row
            })
            .collect())
    }

    fn map_snapshot_words(&mut self, buffer: &wgpu::Buffer) -> Result<Vec<u32>, WorkbenchGpuError> {
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        if self.device.poll(wgpu::PollType::wait_indefinitely()).is_err()
            || !matches!(rx.recv(), Ok(Ok(())))
            || self.device_lost.load(Ordering::Acquire)
        {
            return self.fail_workbench_lost(ERR_UNAVAIL);
        }
        let Ok(mapped) = buffer.slice(..).get_mapped_range() else {
            buffer.unmap();
            return self.fail_workbench_lost(ERR_UNAVAIL);
        };
        let words = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        buffer.unmap();
        Ok(words)
    }
}

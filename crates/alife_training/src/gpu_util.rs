//! Shared wgpu compute pipeline, bind-group, staging-pool and readback helpers.
use std::{num::NonZeroU64, ops::Range, sync::mpsc};

use alife_core::ScaffoldContractError;
use alife_runtime::{GpuAuthoritativeSession, GpuSessionConsumerKind};
use wgpu::util::DeviceExt;

use crate::TrainingError;

pub(crate) fn buffer_init<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &'static str,
    contents: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(contents),
        usage,
    })
}

pub(crate) fn zero_buffer(
    device: &wgpu::Device,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage,
        mapped_at_creation: false,
    })
}

pub(crate) fn staging_buffer(device: &wgpu::Device, label: &'static str, size: u64) -> wgpu::Buffer {
    zero_buffer(device, label, size, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ)
}

/// Reusable `MAP_READ | COPY_DST` staging buffer that grows on demand.
pub(crate) struct StagingPool {
    label: &'static str,
    buffer: Option<wgpu::Buffer>,
}

impl StagingPool {
    pub(crate) const fn new(label: &'static str) -> Self {
        Self { label, buffer: None }
    }

    pub(crate) fn acquire(&mut self, device: &wgpu::Device, bytes: u64) -> &wgpu::Buffer {
        let need = bytes.max(4);
        if self.buffer.as_ref().is_none_or(|b| b.size() < need) {
            self.buffer = Some(staging_buffer(device, self.label, need));
        }
        self.buffer.as_ref().unwrap()
    }

    pub(crate) fn read_finite_f32(
        &mut self,
        session: &GpuAuthoritativeSession,
        source: &wgpu::Buffer,
        offset: u64,
        count: usize,
    ) -> Result<Vec<f32>, TrainingError> {
        let end = (count as u64)
            .checked_mul(4)
            .and_then(|n| offset.checked_add(n))
            .ok_or(TrainingError::MalformedReadback)?;
        let values = self.read_session_f32(session, source, offset..end)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(TrainingError::MalformedReadback);
        }
        Ok(values)
    }

    pub(crate) fn read_session_f32(
        &mut self,
        session: &GpuAuthoritativeSession,
        source: &wgpu::Buffer,
        range: Range<u64>,
    ) -> Result<Vec<f32>, TrainingError> {
        if session.authority().consumer() != GpuSessionConsumerKind::Training
            || range.start >= range.end
            || range.end > source.size()
            || !range.start.is_multiple_of(4)
            || !range.end.is_multiple_of(4)
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let (device, queue) = session.backend().offline_training_device_queue()?;
        let bytes = range.end - range.start;
        let label = self.label;
        let staging = self.acquire(device, bytes);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.copy_buffer_to_buffer(source, range.start, staging, 0, bytes);
        submit_and_map_read(device, queue, encoder, staging, bytes, |mapped| {
            bytemuck::try_cast_slice(mapped).map(<[f32]>::to_vec).map_err(|_| TrainingError::MalformedReadback)
        })
    }
}

pub(crate) fn bind_group_layout(
    device: &wgpu::Device,
    label: &'static str,
    bindings: &[wgpu::BufferBindingType],
    dynamic_binding0_min: Option<NonZeroU64>,
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = bindings
        .iter()
        .enumerate()
        .map(|(i, &ty)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: i == 0 && dynamic_binding0_min.is_some(),
                min_binding_size: if i == 0 { dynamic_binding0_min } else { None },
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
}

pub(crate) fn bind_group(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}

pub(crate) fn pipeline_layout(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    })
}

pub(crate) fn shader_module(device: &wgpu::Device, label: &'static str, wgsl: &'static str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    })
}

pub(crate) fn compute_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &'static str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub(crate) fn dispatch_compute(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    dynamic_offsets: &[u32],
    groups: [u32; 3],
    label: &'static str,
) {
    let mut pass =
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, dynamic_offsets);
    pass.dispatch_workgroups(groups[0].max(1), groups[1].max(1), groups[2].max(1));
}

pub(crate) fn submit_and_map_read<R>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: wgpu::CommandEncoder,
    staging: &wgpu::Buffer,
    bytes: u64,
    decode: impl FnOnce(&[u8]) -> Result<R, TrainingError>,
) -> Result<R, TrainingError> {
    let command = encoder.finish();
    let (tx, rx) = mpsc::channel();
    command.map_buffer_on_submit(staging, wgpu::MapMode::Read, 0..bytes, move |r| {
        let _ = tx.send(r);
    });
    let submission = queue.submit(Some(command));
    if device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err()
        || rx.recv().ok().and_then(Result::ok).is_none()
    {
        return Err(TrainingError::GpuSubmission);
    }
    let mapped = staging.slice(..bytes).get_mapped_range().map_err(|_| {
        staging.unmap();
        TrainingError::GpuSubmission
    })?;
    let result = decode(&mapped);
    drop(mapped);
    staging.unmap();
    result
}

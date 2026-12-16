//! Full sampled residual updates on frozen production GPU features.
use super::{invalid, PpoValueHeadCheckpoint};
use crate::{gpu_util, AdamWConfig, TrainingError};
use alife_runtime::{GpuAuthoritativeSession, GpuSessionConsumerKind};
use std::cell::RefCell;
use wgpu::BufferUsages;

pub const CRITIC_RESIDUAL_WGSL: &str = include_str!("../../shaders/critic_residual.wgsl");

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CriticResidualRow {
    pub current: u32,
    pub next: u32,
    pub reward: f32,
    pub discount: f32,
}

pub struct FrozenCriticResidualExperiment {
    features: wgpu::Buffer,
    rows: wgpu::Buffer,
    head: wgpu::Buffer,
    header: wgpu::Buffer,
    output: wgpu::Buffer,
    bind: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    predict: wgpu::ComputePipeline,
    gradient: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    feature_count: u32,
    row_count: u32,
    fit_rows: u32,
    step: u32,
    last_policy: Option<u64>,
    staging: RefCell<gpu_util::StagingPool>,
}

impl FrozenCriticResidualExperiment {
    pub fn new(
        session: &GpuAuthoritativeSession,
        checkpoint: &PpoValueHeadCheckpoint,
        features: &[Vec<f32>],
        rows: &[CriticResidualRow],
        fit_rows: usize,
    ) -> Result<Self, TrainingError> {
        checkpoint.validate()?;
        if session.authority().consumer() != GpuSessionConsumerKind::Training {
            return Err(invalid());
        }
        validate_batch(checkpoint.feature_count, features, rows, fit_rows)?;
        let (device, _) = session.backend().offline_training_device_queue()?;
        let features = gpu_util::buffer_init(
            device,
            "critic-fixed-GPU-feature-corpus",
            &features.concat(),
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let rows_buf = gpu_util::buffer_init(
            device,
            "critic-real-transition-rows",
            &row_words(checkpoint.feature_count, rows),
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let mut head_words = checkpoint.parameters.clone();
        head_words.resize((checkpoint.feature_count as usize + 1) * 4 + 1, 0.0);
        let head = gpu_util::buffer_init(
            device,
            "critic-existing-weights-Adam-and-gradient",
            &head_words,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let header = gpu_util::buffer_init(
            device,
            "critic-residual-header",
            &[0u8; 64],
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let output = gpu_util::zero_buffer(
            device,
            "critic-residual-values",
            rows.len() as u64 * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = gpu_util::bind_group_layout(
            device,
            "critic-residual-layout",
            &[wgpu::BufferBindingType::Uniform, ro, ro, rw, rw],
            None,
        );
        let bind = gpu_util::bind_group(
            device,
            "critic-residual-bind",
            &layout,
            &[&header, &features, &rows_buf, &head, &output],
        );
        let pl = gpu_util::pipeline_layout(device, "critic-residual-pipelines", &layout);
        let shader = gpu_util::shader_module(device, "critic-full-Bellman-residual", CRITIC_RESIDUAL_WGSL);
        Ok(Self {
            predict: gpu_util::compute_pipeline(device, &pl, &shader, "predict"),
            gradient: gpu_util::compute_pipeline(device, &pl, &shader, "gradient"),
            update: gpu_util::compute_pipeline(device, &pl, &shader, "update"),
            head,
            header,
            output,
            bind,
            layout,
            features,
            rows: rows_buf,
            feature_count: checkpoint.feature_count,
            row_count: rows.len() as u32,
            fit_rows: fit_rows as u32,
            step: checkpoint.optimizer_step,
            last_policy: checkpoint.last_updated_policy_version,
            staging: RefCell::new(gpu_util::StagingPool::new("critic-residual-readback")),
        })
    }

    pub fn replace_batch(
        &mut self,
        session: &GpuAuthoritativeSession,
        features: &[Vec<f32>],
        rows: &[CriticResidualRow],
        fit_rows: usize,
    ) -> Result<(), TrainingError> {
        if session.authority().consumer() != GpuSessionConsumerKind::Training {
            return Err(invalid());
        }
        validate_batch(self.feature_count, features, rows, fit_rows)?;
        let (device, queue) = session.backend().offline_training_device_queue()?;
        let (fw, rw_words) = (features.concat(), row_words(self.feature_count, rows));
        let mut rebound = false;
        for (buf, label, bytes) in [
            (&mut self.features, "critic-fixed-GPU-feature-corpus", bytemuck::cast_slice::<f32, u8>(&fw)),
            (&mut self.rows, "critic-real-transition-rows", bytemuck::cast_slice::<u32, u8>(&rw_words)),
        ] {
            if bytes.len() as u64 > buf.size() {
                *buf = gpu_util::buffer_init(device, label, bytes, BufferUsages::STORAGE | BufferUsages::COPY_DST);
                rebound = true;
            } else {
                queue.write_buffer(buf, 0, bytes);
            }
        }
        if rows.len() as u64 * 16 > self.output.size() {
            self.output = gpu_util::zero_buffer(
                device,
                "critic-residual-values",
                rows.len() as u64 * 16,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            );
            rebound = true;
        }
        if rebound {
            self.bind = gpu_util::bind_group(
                device,
                "critic-residual-bind",
                &self.layout,
                &[&self.header, &self.features, &self.rows, &self.head, &self.output],
            );
        }
        self.row_count = rows.len() as u32;
        self.fit_rows = fit_rows as u32;
        Ok(())
    }

    fn upload(
        &self,
        session: &GpuAuthoritativeSession,
        cfg: AdamWConfig,
        step: u32,
        coeff: f32,
    ) -> Result<(), TrainingError> {
        cfg.validate()?;
        if !coeff.is_finite() || coeff <= 0.0 {
            return Err(invalid());
        }
        let words = [
            self.feature_count,
            self.row_count,
            self.fit_rows,
            step,
            cfg.learning_rate.to_bits(),
            cfg.beta1.to_bits(),
            cfg.beta2.to_bits(),
            cfg.epsilon.to_bits(),
            cfg.weight_decay.to_bits(),
            cfg.gradient_clip.to_bits(),
            coeff.to_bits(),
            0,
            0,
            0,
            0,
            0,
        ];
        session.backend().offline_training_device_queue()?.1.write_buffer(
            &self.header,
            0,
            bytemuck::cast_slice(&words),
        );
        Ok(())
    }

    fn dispatch(&self, enc: &mut wgpu::CommandEncoder, pipe: &wgpu::ComputePipeline, groups: u32) {
        gpu_util::dispatch_compute(enc, pipe, &self.bind, &[], [groups, 1, 1], "critic-only-residual");
    }

    fn read_f32(
        &self,
        session: &GpuAuthoritativeSession,
        src: &wgpu::Buffer,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<f32>, TrainingError> {
        self.staging.borrow_mut().read_session_f32(session, src, range)
    }

    pub fn step(&mut self, session: &GpuAuthoritativeSession, config: AdamWConfig) -> Result<(), TrainingError> {
        self.step_with_coefficient(session, config, 1.0)
    }

    pub fn step_with_coefficient(
        &mut self,
        session: &GpuAuthoritativeSession,
        config: AdamWConfig,
        coeff: f32,
    ) -> Result<(), TrainingError> {
        let next = self.step.checked_add(1).ok_or_else(invalid)?;
        self.upload(session, config, next, coeff)?;
        let (device, queue) = session.backend().offline_training_device_queue()?;
        let mut enc = device.create_command_encoder(&Default::default());
        self.dispatch(&mut enc, &self.predict, self.row_count.div_ceil(64));
        self.dispatch(&mut enc, &self.gradient, (self.feature_count + 1).div_ceil(64));
        self.dispatch(&mut enc, &self.update, 1);
        queue.submit(Some(enc.finish()));
        let flag = u64::from(self.feature_count + 1) * 16;
        if self.read_f32(session, &self.head, flag..flag + 4)?.as_slice() != [1.0] {
            return Err(TrainingError::MalformedReadback);
        }
        self.step = next;
        Ok(())
    }

    pub fn evaluate(&self, session: &GpuAuthoritativeSession) -> Result<Vec<[f32; 4]>, TrainingError> {
        self.upload(session, AdamWConfig::default(), self.step.max(1), 1.0)?;
        let (device, queue) = session.backend().offline_training_device_queue()?;
        let mut enc = device.create_command_encoder(&Default::default());
        self.dispatch(&mut enc, &self.predict, self.row_count.div_ceil(64));
        queue.submit(Some(enc.finish()));
        let words = self.read_f32(session, &self.output, 0..u64::from(self.row_count) * 16)?;
        if words.iter().any(|v| !v.is_finite()) {
            return Err(TrainingError::MalformedReadback);
        }
        Ok(words.as_chunks::<4>().0.to_vec())
    }

    pub fn gradient_snapshot(&self, session: &GpuAuthoritativeSession) -> Result<Vec<f32>, TrainingError> {
        self.upload(session, AdamWConfig::default(), self.step.max(1), 1.0)?;
        let (device, queue) = session.backend().offline_training_device_queue()?;
        let mut enc = device.create_command_encoder(&Default::default());
        self.dispatch(&mut enc, &self.predict, self.row_count.div_ceil(64));
        self.dispatch(&mut enc, &self.gradient, (self.feature_count + 1).div_ceil(64));
        queue.submit(Some(enc.finish()));
        let start = u64::from(self.feature_count + 1) * 12;
        self.read_f32(session, &self.head, start..start + u64::from(self.feature_count + 1) * 4)
    }

    pub fn checkpoint(&self, session: &GpuAuthoritativeSession) -> Result<PpoValueHeadCheckpoint, TrainingError> {
        let cp = PpoValueHeadCheckpoint {
            feature_count: self.feature_count,
            optimizer_step: self.step,
            last_updated_policy_version: self.last_policy,
            parameters: self.read_f32(session, &self.head, 0..u64::from(self.feature_count + 1) * 12)?,
        };
        cp.validate()?;
        Ok(cp)
    }
}

fn validate_batch(
    feature_count: u32,
    features: &[Vec<f32>],
    rows: &[CriticResidualRow],
    fit_rows: usize,
) -> Result<(), TrainingError> {
    if rows.is_empty()
        || rows.len() > 4096
        || fit_rows == 0
        || fit_rows > rows.len()
        || features.is_empty()
        || features.len() > 8192
        || features.iter().any(|r| r.len() != feature_count as usize || r.iter().any(|v| !v.is_finite()))
        || rows.iter().any(|r| {
            r.current as usize >= features.len()
                || r.next as usize >= features.len()
                || !r.reward.is_finite()
                || !r.discount.is_finite()
                || !(0.0..=1.0).contains(&r.discount)
        })
    {
        return Err(invalid());
    }
    Ok(())
}

fn row_words(feature_count: u32, rows: &[CriticResidualRow]) -> Vec<u32> {
    rows.iter()
        .flat_map(|r| [r.current * feature_count, r.next * feature_count, r.reward.to_bits(), r.discount.to_bits()])
        .collect()
}

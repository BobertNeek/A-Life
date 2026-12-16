//! Offline PPO bookkeeping and GPU objective over the existing sparse-graph replay.
//! Never runs a CPU neural forward pass or owns a second GPU session.

use std::borrow::Borrow;
use std::cell::RefCell;
use std::ops::Range;

use alife_core::ScaffoldContractError;
use alife_runtime::{GpuAuthoritativeSession, GpuSessionConsumerKind};
use wgpu::{BufferUsages, CommandEncoder, CommandEncoderDescriptor};

use crate::{
    gpu_util, AdamWConfig, FoundationTrainer, ReplaySpeechPayloadDiagnostics, ReplaySpeechTarget, TrainingError,
    TrainingSequence, MAX_TRAINING_SEQUENCE_TICKS,
};

mod critic_calibration;
pub use critic_calibration::*;

pub const PPO_MAX_CANDIDATES: usize = 32;
pub const PPO_MOTOR_SLOTS: usize = 6;
pub const PPO_ROW_WORDS: usize = 64;
pub const PPO_METRIC_WORDS: usize = 8;
pub const PPO_WGSL: &str = include_str!("../shaders/foundation_ppo.wgsl");
const PPO_MAX_SAMPLE_CAPACITY: u32 = (64 * MAX_TRAINING_SEQUENCE_TICKS) as u32;

fn invalid() -> TrainingError {
    ScaffoldContractError::InvalidDecisionEvidence.into()
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PpoConfig {
    pub clip_ratio: f32,
    pub epochs: u32,
    pub target_kl: f32,
    pub entropy_coefficient: f32,
    pub value_coefficient: f32,
    pub discount_half_life_seconds: f32,
    pub gae_half_life_seconds: f32,
    pub temperature: f32,
    pub value_optimizer: AdamWConfig,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            clip_ratio: 0.2,
            epochs: 2,
            target_kl: 0.02,
            entropy_coefficient: 0.01,
            value_coefficient: 0.5,
            discount_half_life_seconds: 60.0,
            gae_half_life_seconds: 10.0,
            temperature: 1.0,
            value_optimizer: AdamWConfig::default(),
        }
    }
}

impl PpoConfig {
    pub fn validate(self) -> Result<(), TrainingError> {
        self.value_optimizer.validate()?;
        let finite = [
            self.clip_ratio,
            self.target_kl,
            self.entropy_coefficient,
            self.value_coefficient,
            self.discount_half_life_seconds,
            self.gae_half_life_seconds,
            self.temperature,
        ]
        .into_iter()
        .all(f32::is_finite);
        if self.epochs == 0
            || !finite
            || !(0.0..1.0).contains(&self.clip_ratio)
            || self.clip_ratio == 0.0
            || self.target_kl <= 0.0
            || self.entropy_coefficient < 0.0
            || self.value_coefficient < 0.0
            || self.discount_half_life_seconds <= 0.0
            || self.gae_half_life_seconds <= 0.0
            || self.temperature <= 0.0
        {
            return Err(invalid());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PpoJointAction {
    pub candidate_count: u16,
    pub representative_mask: u32,
    pub motor_masks: [u32; PPO_MOTOR_SLOTS],
    pub representative: u16,
    pub forced_slots: Vec<Option<u8>>,
    pub motor_candidates: [Option<u16>; PPO_MOTOR_SLOTS],
    pub old_joint_log_probability: f32,
    pub temperature: f32,
}

impl PpoJointAction {
    pub fn validate(&self, temperature: f32) -> Result<(), TrainingError> {
        let count = usize::from(self.candidate_count);
        if count == 0
            || count > PPO_MAX_CANDIDATES
            || self.forced_slots.len() != count
            || usize::from(self.representative) >= count
            || !self.old_joint_log_probability.is_finite()
            || self.old_joint_log_probability > 1.0e-5
            || self.temperature.to_bits() != temperature.to_bits()
            || !self.temperature.is_finite()
            || self.temperature <= 0.0
        {
            return Err(invalid());
        }
        let valid_bits = u32::MAX >> (32 - count);
        if self.representative_mask == 0
            || self.representative_mask & !valid_bits != 0
            || self.representative_mask & (1 << self.representative) == 0
            || self.forced_slots.iter().flatten().any(|s| usize::from(*s) >= PPO_MOTOR_SLOTS)
        {
            return Err(invalid());
        }
        let forced = self.forced_slots[usize::from(self.representative)];
        for (slot, mask) in self.motor_masks.iter().copied().enumerate() {
            if mask & !self.representative_mask != 0
                || self
                    .forced_slots
                    .iter()
                    .copied()
                    .enumerate()
                    .any(|(c, fs)| mask & (1 << c) != 0 && fs != Some(slot as u8))
            {
                return Err(invalid());
            }
            match self.motor_candidates[slot] {
                Some(i) if forced == Some(slot as u8) && i == self.representative => {}
                Some(i) if forced != Some(slot as u8) && usize::from(i) < count && mask & (1 << i) != 0 => {}
                None if forced != Some(slot as u8) && mask == 0 => {}
                _ => return Err(invalid()),
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImitationTarget {
    pub representative: Option<u32>,
    pub motors: [Option<u32>; PPO_MOTOR_SLOTS],
}

impl ImitationTarget {
    pub const fn unlabeled() -> Self {
        Self { representative: None, motors: [None; PPO_MOTOR_SLOTS] }
    }
    pub fn is_labeled(&self) -> bool {
        self.representative.is_some() || self.motors.iter().any(Option::is_some)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImitationExample {
    pub candidate_count: u16,
    pub representative_mask: u32,
    pub motor_masks: [u32; PPO_MOTOR_SLOTS],
    pub forced_slots: Vec<Option<u8>>,
    pub target: ImitationTarget,
}

impl ImitationExample {
    pub fn validate(&self) -> Result<(), TrainingError> {
        let count = usize::from(self.candidate_count);
        if count == 0 || count > PPO_MAX_CANDIDATES || self.forced_slots.len() != count {
            return Err(invalid());
        }
        let bits = u32::MAX >> (32 - count);
        if self.representative_mask == 0
            || self.representative_mask & !bits != 0
            || self.forced_slots.iter().flatten().any(|s| usize::from(*s) >= PPO_MOTOR_SLOTS)
            || self.target.representative.is_some_and(|m| m == 0 || m & !self.representative_mask != 0)
            || !self.target.is_labeled()
        {
            return Err(invalid());
        }
        for slot in 0..PPO_MOTOR_SLOTS {
            let possible =
                (0..count).filter(|c| self.forced_slots[*c] == Some(slot as u8)).fold(0, |m, c| m | (1u32 << c))
                    & self.representative_mask;
            if self.motor_masks[slot] & !possible != 0
                || self.target.motors[slot].is_some_and(|m| m == 0 || m & !possible != 0)
            {
                return Err(invalid());
            }
        }
        let possible = self.target.representative.unwrap_or(self.representative_mask);
        if !(0..count).any(|c| {
            possible & (1 << c) != 0
                && (0..PPO_MOTOR_SLOTS).all(|slot| {
                    self.target.motors[slot].is_none_or(|mask| {
                        if self.forced_slots[c] == Some(slot as u8) {
                            mask & (1 << c) != 0
                        } else {
                            mask & self.motor_masks[slot] != 0
                        }
                    })
                })
        }) {
            return Err(invalid());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PpoBoundary {
    Continuing,
    Terminated,
    Truncated,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PpoTransition {
    pub policy_version: u64,
    pub trajectory_id: u64,
    pub step: u64,
    pub action: PpoJointAction,
    pub reward: f32,
    pub old_value: f32,
    pub next_value: f32,
    pub elapsed_seconds: f32,
    pub boundary: PpoBoundary,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PpoBatch {
    policy_version: u64,
    transitions: Vec<PpoTransition>,
    advantages: Vec<f32>,
    returns: Vec<f32>,
    actor_advantage_centering_mean: Option<f64>,
}

impl PpoBatch {
    pub fn from_rollout(
        policy_version: u64,
        transitions: Vec<PpoTransition>,
        config: PpoConfig,
    ) -> Result<Self, TrainingError> {
        config.validate()?;
        if transitions.is_empty() {
            return Err(invalid());
        }
        for (i, t) in transitions.iter().enumerate() {
            t.action.validate(config.temperature)?;
            if t.policy_version != policy_version
                || ![t.reward, t.old_value, t.next_value, t.elapsed_seconds].into_iter().all(f32::is_finite)
                || t.elapsed_seconds <= 0.0
                || (t.boundary == PpoBoundary::Terminated && t.next_value != 0.0)
            {
                return Err(invalid());
            }
            if t.boundary == PpoBoundary::Continuing {
                let next = transitions.get(i + 1).ok_or_else(invalid)?;
                if next.trajectory_id != t.trajectory_id
                    || t.step.checked_add(1) != Some(next.step)
                    || t.next_value.to_bits() != next.old_value.to_bits()
                {
                    return Err(invalid());
                }
            }
        }
        let mut advantages = vec![0.0; transitions.len()];
        let mut returns = vec![0.0; transitions.len()];
        let mut tail = 0.0_f64;
        for (i, t) in transitions.iter().enumerate().rev() {
            let dt = f64::from(t.elapsed_seconds);
            let gamma = (-std::f64::consts::LN_2 * dt / f64::from(config.discount_half_life_seconds)).exp();
            let lambda = (-std::f64::consts::LN_2 * dt / f64::from(config.gae_half_life_seconds)).exp();
            let bootstrap = if t.boundary == PpoBoundary::Terminated { 0.0 } else { f64::from(t.next_value) };
            let delta = f64::from(t.reward) + gamma * bootstrap - f64::from(t.old_value);
            tail = delta + if t.boundary == PpoBoundary::Continuing { gamma * lambda * tail } else { 0.0 };
            advantages[i] = tail as f32;
            returns[i] = (tail + f64::from(t.old_value)) as f32;
            if !advantages[i].is_finite() || !returns[i].is_finite() {
                return Err(invalid());
            }
        }
        Ok(Self { policy_version, transitions, advantages, returns, actor_advantage_centering_mean: None })
    }

    pub fn len(&self) -> usize {
        self.transitions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.transitions.is_empty()
    }
    pub fn policy_version(&self) -> u64 {
        self.policy_version
    }
    pub fn advantages(&self) -> &[f32] {
        &self.advantages
    }
    pub fn actor_advantage_centering_mean(&self) -> Option<f64> {
        self.actor_advantage_centering_mean
    }
    pub fn returns(&self) -> &[f32] {
        &self.returns
    }
    pub fn transitions(&self) -> &[PpoTransition] {
        &self.transitions
    }

    pub fn center_actor_advantages(&mut self) -> Result<f64, TrainingError> {
        if self.advantages.is_empty() {
            return Err(invalid());
        }
        let mean = self.advantages.iter().map(|&v| f64::from(v)).sum::<f64>() / self.advantages.len() as f64;
        if !mean.is_finite() || self.advantages.iter().any(|&v| !((f64::from(v) - mean) as f32).is_finite()) {
            return Err(invalid());
        }
        self.actor_advantage_centering_mean = Some(mean);
        Ok(mean)
    }

    pub fn actor_advantage(&self, index: usize) -> Option<f32> {
        self.advantages
            .get(index)
            .map(|&v| self.actor_advantage_centering_mean.map_or(v, |m| (f64::from(v) - m) as f32))
    }

    fn matches_replay_rows(&self, counts: impl Iterator<Item = usize>) -> bool {
        self.transitions.iter().map(|t| usize::from(t.action.candidate_count)).eq(counts)
    }

    pub fn window(&self, range: Range<usize>) -> Result<Self, TrainingError> {
        if range.start >= range.end || range.end > self.len() {
            return Err(invalid());
        }
        Ok(Self {
            policy_version: self.policy_version,
            transitions: self.transitions[range.clone()].to_vec(),
            advantages: self.advantages[range.clone()].to_vec(),
            returns: self.returns[range].to_vec(),
            actor_advantage_centering_mean: self.actor_advantage_centering_mean,
        })
    }

    pub fn validate_policy_version(&self, collection_version: u64) -> Result<(), TrainingError> {
        if self.policy_version != collection_version {
            return Err(invalid());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpoReplayRow {
    pub logits_word_offset: u32,
    pub features_word_offset: u32,
}

pub struct PpoGpuObjective {
    header: wgpu::Buffer,
    rows: wgpu::Buffer,
    output: wgpu::Buffer,
    value_head: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    value_forward: wgpu::ComputePipeline,
    objective: wgpu::ComputePipeline,
    value_gradients: wgpu::ComputePipeline,
    value_preflight: wgpu::ComputePipeline,
    value_update: wgpu::ComputePipeline,
    imitation_replace: wgpu::ComputePipeline,
    imitation_add: wgpu::ComputePipeline,
    value_accum_clear: wgpu::ComputePipeline,
    value_accum_add: wgpu::ComputePipeline,
    value_accum_finish: wgpu::ComputePipeline,
    imitation_ready: bool,
    capacity: u32,
    feature_count: u32,
    sample_count: u32,
    objective_ready: bool,
    logits_words: u64,
    feature_words: u64,
    staging: RefCell<gpu_util::StagingPool>,
}

impl PpoGpuObjective {
    pub fn new(
        session: &GpuAuthoritativeSession,
        logits: &wgpu::Buffer,
        features: &wgpu::Buffer,
        feature_count: u32,
        sample_capacity: u32,
    ) -> Result<Self, TrainingError> {
        if session.authority().consumer() != GpuSessionConsumerKind::Training
            || feature_count == 0
            || sample_capacity == 0
            || sample_capacity > PPO_MAX_SAMPLE_CAPACITY
            || !logits.usage().contains(BufferUsages::STORAGE)
            || !features.usage().contains(BufferUsages::STORAGE)
        {
            return Err(invalid());
        }
        let (device, _) = session.backend().offline_training_device_queue()?;
        let limits = device.limits();
        let max_binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let (rows_b, out_b, head_b) = (
            u64::from(sample_capacity) * PPO_ROW_WORDS as u64 * 4,
            (u64::from(sample_capacity) * 45 + 1) * 4,
            (u64::from(feature_count) + 1) * 20,
        );
        if head_b > max_binding || rows_b > max_binding || out_b > max_binding {
            return Err(invalid());
        }
        let header = gpu_util::zero_buffer(device, "ppo-header", 128, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let rows =
            gpu_util::zero_buffer(device, "ppo-rollout-rows", rows_b, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let output = gpu_util::zero_buffer(
            device,
            "ppo-adjoints-metrics-values",
            out_b,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let value_head = gpu_util::zero_buffer(
            device,
            "ppo-detached-value-head",
            head_b,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = gpu_util::bind_group_layout(
            device,
            "ppo-objective-layout",
            &[wgpu::BufferBindingType::Uniform, ro, ro, ro, rw, rw],
            None,
        );
        let bind_group = gpu_util::bind_group(
            device,
            "ppo-objective-bind-group",
            &layout,
            &[&header, &rows, logits, features, &output, &value_head],
        );
        let pl = gpu_util::pipeline_layout(device, "ppo-objective-pipeline-layout", &layout);
        let shader = gpu_util::shader_module(device, "foundation-ppo", PPO_WGSL);
        let p = |ep| gpu_util::compute_pipeline(device, &pl, &shader, ep);
        Ok(Self {
            value_forward: p("ppo_value_forward"),
            objective: p("ppo_objective"),
            value_gradients: p("ppo_value_gradients"),
            value_preflight: p("ppo_value_preflight"),
            value_update: p("ppo_value_update"),
            imitation_replace: p("imitation_replace"),
            imitation_add: p("imitation_add"),
            value_accum_clear: p("value_accum_clear"),
            value_accum_add: p("value_accum_add"),
            value_accum_finish: p("value_accum_finish"),
            imitation_ready: false,
            header,
            rows,
            output,
            value_head,
            bind_group_layout: layout,
            bind_group,
            capacity: sample_capacity,
            feature_count,
            sample_count: 0,
            objective_ready: false,
            logits_words: logits.size() / 4,
            feature_words: features.size() / 4,
            staging: RefCell::new(gpu_util::StagingPool::new("ppo-readback")),
        })
    }

    pub fn rebind_buffers(
        &mut self,
        session: &GpuAuthoritativeSession,
        logits: &wgpu::Buffer,
        features: &wgpu::Buffer,
    ) -> Result<(), TrainingError> {
        self.ensure_capacity_and_rebind(session, logits, features, self.capacity, true)
    }

    pub(crate) fn ensure_capacity_and_rebind(
        &mut self,
        session: &GpuAuthoritativeSession,
        logits: &wgpu::Buffer,
        features: &wgpu::Buffer,
        required_capacity: u32,
        force_rebind: bool,
    ) -> Result<(), TrainingError> {
        if session.authority().consumer() != GpuSessionConsumerKind::Training
            || required_capacity == 0
            || required_capacity > PPO_MAX_SAMPLE_CAPACITY
            || !logits.usage().contains(BufferUsages::STORAGE)
            || !features.usage().contains(BufferUsages::STORAGE)
        {
            return Err(invalid());
        }
        let mut need_bind = force_rebind;
        if required_capacity > self.capacity {
            let (device, _) = session.backend().offline_training_device_queue()?;
            let new_cap = required_capacity
                .checked_next_power_of_two()
                .unwrap_or(required_capacity)
                .clamp(required_capacity, PPO_MAX_SAMPLE_CAPACITY);
            let (rows_b, out_b) = (u64::from(new_cap) * PPO_ROW_WORDS as u64 * 4, (u64::from(new_cap) * 45 + 1) * 4);
            let limits = device.limits();
            let max_b = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
            if rows_b > max_b || out_b > max_b {
                return Err(invalid());
            }
            self.rows = gpu_util::zero_buffer(
                device,
                "ppo-rollout-rows",
                rows_b,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            );
            self.output = gpu_util::zero_buffer(
                device,
                "ppo-adjoints-metrics-values",
                out_b,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            );
            self.capacity = new_cap;
            need_bind = true;
        }
        if need_bind {
            let (device, _) = session.backend().offline_training_device_queue()?;
            self.bind_group = gpu_util::bind_group(
                device,
                "ppo-objective-bind-group",
                &self.bind_group_layout,
                &[&self.header, &self.rows, logits, features, &self.output, &self.value_head],
            );
        }
        self.logits_words = logits.size() / 4;
        self.feature_words = features.size() / 4;
        self.sample_count = 0;
        self.objective_ready = false;
        self.imitation_ready = false;
        Ok(())
    }

    pub fn upload(
        &mut self,
        session: &GpuAuthoritativeSession,
        batch: &PpoBatch,
        replay: &[PpoReplayRow],
        config: PpoConfig,
        value_optimizer_step: u32,
        collection_policy_version: u64,
    ) -> Result<(), TrainingError> {
        self.upload_batches(session, &[batch], replay, config, value_optimizer_step, collection_policy_version)
    }

    fn pack_action_masks(
        row: &mut [u32],
        count: u16,
        rep_mask: u32,
        motor_masks: &[u32; PPO_MOTOR_SLOTS],
        forced_slots: &[Option<u8>],
        logits_off: u32,
    ) {
        row[0] = u32::from(count);
        row[6] = rep_mask;
        row[7..13].copy_from_slice(motor_masks);
        row[19..51].fill(u32::MAX);
        for (c, slot) in forced_slots.iter().enumerate() {
            row[19 + c] = slot.map_or(u32::MAX, u32::from);
        }
        row[51] = logits_off;
    }

    fn upload_batches(
        &mut self,
        session: &GpuAuthoritativeSession,
        batches: &[&PpoBatch],
        replay: &[PpoReplayRow],
        config: PpoConfig,
        value_optimizer_step: u32,
        collection_policy_version: u64,
    ) -> Result<(), TrainingError> {
        config.validate()?;
        if session.authority().consumer() != GpuSessionConsumerKind::Training
            || batches.is_empty()
            || value_optimizer_step == 0
        {
            return Err(invalid());
        }
        let mut total = 0_usize;
        for b in batches {
            b.validate_policy_version(collection_policy_version)?;
            total = total.checked_add(b.len()).ok_or_else(invalid)?;
        }
        if total == 0 || total > self.capacity as usize || replay.len() != total {
            return Err(invalid());
        }
        let mut rows = vec![0_u32; total * PPO_ROW_WORDS];
        let mut flat = 0_usize;
        for b in batches {
            for (i, t) in b.transitions.iter().enumerate() {
                let rr = replay[flat];
                let a = &t.action;
                a.validate(config.temperature)?;
                if u64::from(rr.logits_word_offset) + u64::from(a.candidate_count) > self.logits_words
                    || u64::from(rr.features_word_offset) + u64::from(self.feature_count) > self.feature_words
                {
                    return Err(invalid());
                }
                let row = &mut rows[flat * PPO_ROW_WORDS..(flat + 1) * PPO_ROW_WORDS];
                Self::pack_action_masks(
                    row,
                    a.candidate_count,
                    a.representative_mask,
                    &a.motor_masks,
                    &a.forced_slots,
                    rr.logits_word_offset,
                );
                row[1] = u32::from(a.representative);
                row[2] = a.old_joint_log_probability.to_bits();
                row[3] = b.actor_advantage(i).ok_or_else(invalid)?.to_bits();
                row[4] = b.returns[i].to_bits();
                row[5] = t.old_value.to_bits();
                for s in 0..PPO_MOTOR_SLOTS {
                    row[13 + s] = a.motor_candidates[s].map_or(u32::MAX, u32::from);
                }
                row[52] = rr.features_word_offset;
                flat += 1;
            }
        }
        let adam = config.value_optimizer;
        let mut header = [0_u32; 32];
        header[..15].copy_from_slice(&[
            total as u32,
            self.feature_count,
            self.capacity,
            value_optimizer_step,
            config.clip_ratio.to_bits(),
            config.entropy_coefficient.to_bits(),
            config.value_coefficient.to_bits(),
            config.temperature.to_bits(),
            adam.learning_rate.to_bits(),
            adam.beta1.to_bits(),
            adam.beta2.to_bits(),
            adam.epsilon.to_bits(),
            adam.weight_decay.to_bits(),
            adam.gradient_clip.to_bits(),
            config.target_kl.to_bits(),
        ]);
        let (_, queue) = session.backend().offline_training_device_queue()?;
        queue.write_buffer(&self.header, 0, bytemuck::cast_slice(&header));
        queue.write_buffer(&self.rows, 0, bytemuck::cast_slice(&rows));
        self.imitation_ready = false;
        self.sample_count = total as u32;
        self.objective_ready = true;
        Ok(())
    }

    pub fn upload_value_features(
        &mut self,
        session: &GpuAuthoritativeSession,
        offsets: &[u32],
    ) -> Result<(), TrainingError> {
        if session.authority().consumer() != GpuSessionConsumerKind::Training
            || offsets.is_empty()
            || offsets.len() > self.capacity as usize
            || offsets.iter().any(|o| u64::from(*o) + u64::from(self.feature_count) > self.feature_words)
        {
            return Err(invalid());
        }
        let mut rows = vec![0_u32; offsets.len() * PPO_ROW_WORDS];
        for (i, o) in offsets.iter().enumerate() {
            rows[i * PPO_ROW_WORDS + 52] = *o;
        }
        let mut header = [0_u32; 32];
        header[..3].copy_from_slice(&[offsets.len() as u32, self.feature_count, self.capacity]);
        let (_, queue) = session.backend().offline_training_device_queue()?;
        queue.write_buffer(&self.header, 0, bytemuck::cast_slice(&header));
        queue.write_buffer(&self.rows, 0, bytemuck::cast_slice(&rows));
        self.sample_count = offsets.len() as u32;
        self.objective_ready = false;
        self.imitation_ready = false;
        Ok(())
    }

    pub fn encode_value_predictions(&self, encoder: &mut CommandEncoder) -> Result<(), TrainingError> {
        if self.sample_count == 0 {
            return Err(invalid());
        }
        self.dispatch(encoder, &self.value_forward, self.sample_count.div_ceil(64));
        Ok(())
    }

    pub fn encode_evaluate(&self, encoder: &mut CommandEncoder) -> Result<(), TrainingError> {
        if !self.objective_ready {
            return Err(invalid());
        }
        let rg = self.sample_count.div_ceil(64);
        self.dispatch(encoder, &self.value_forward, rg);
        self.dispatch(encoder, &self.objective, rg);
        self.dispatch(encoder, &self.value_gradients, (self.feature_count + 1).div_ceil(64));
        self.dispatch(encoder, &self.value_preflight, 1);
        Ok(())
    }

    pub fn encode_value_update(&self, encoder: &mut CommandEncoder) -> Result<(), TrainingError> {
        self.encode_value_update_if_enabled(encoder, true)
    }

    fn encode_value_update_if_enabled(&self, encoder: &mut CommandEncoder, enabled: bool) -> Result<(), TrainingError> {
        if value_update_dispatch_enabled(self.objective_ready, enabled)? {
            self.dispatch(encoder, &self.value_update, 1);
        }
        Ok(())
    }

    pub fn upload_imitation(
        &mut self,
        session: &GpuAuthoritativeSession,
        examples: &[ImitationExample],
        replay: &[PpoReplayRow],
        temperature: f32,
        coefficient: f32,
    ) -> Result<(), TrainingError> {
        if examples.is_empty()
            || examples.len() > self.capacity as usize
            || examples.len() != replay.len()
            || !temperature.is_finite()
            || temperature <= 0.0
            || !coefficient.is_finite()
            || coefficient < 0.0
        {
            return Err(invalid());
        }
        let mut rows = vec![0u32; examples.len() * PPO_ROW_WORDS];
        for (i, (ex, rr)) in examples.iter().zip(replay).enumerate() {
            ex.validate()?;
            if u64::from(rr.logits_word_offset) + u64::from(ex.candidate_count) > self.logits_words {
                return Err(invalid());
            }
            let row = &mut rows[i * PPO_ROW_WORDS..(i + 1) * PPO_ROW_WORDS];
            Self::pack_action_masks(
                row,
                ex.candidate_count,
                ex.representative_mask,
                &ex.motor_masks,
                &ex.forced_slots,
                rr.logits_word_offset,
            );
            Self::pack_target(row, &ex.target);
        }
        let mut header = [0u32; 32];
        header[..3].copy_from_slice(&[examples.len() as u32, self.feature_count, self.capacity]);
        header[7] = temperature.to_bits();
        header[15] = coefficient.to_bits();
        header[16] = examples.len() as u32;
        let (_, queue) = session.backend().offline_training_device_queue()?;
        queue.write_buffer(&self.header, 0, bytemuck::cast_slice(&header));
        queue.write_buffer(&self.rows, 0, bytemuck::cast_slice(&rows));
        self.sample_count = examples.len() as u32;
        self.objective_ready = false;
        self.imitation_ready = true;
        Ok(())
    }

    pub fn upload_auxiliary_targets(
        &mut self,
        session: &GpuAuthoritativeSession,
        batch: &PpoBatch,
        targets: &[ImitationTarget],
        coefficient: f32,
    ) -> Result<(), TrainingError> {
        if !self.objective_ready
            || targets.len() != batch.len()
            || batch.len() != self.sample_count as usize
            || !coefficient.is_finite()
            || coefficient < 0.0
        {
            return Err(invalid());
        }
        let mut packed = Vec::with_capacity(targets.len());
        for (t, target) in batch.transitions.iter().zip(targets) {
            let a = &t.action;
            if target.is_labeled() {
                ImitationExample {
                    candidate_count: a.candidate_count,
                    representative_mask: a.representative_mask,
                    motor_masks: a.motor_masks,
                    forced_slots: a.forced_slots.clone(),
                    target: target.clone(),
                }
                .validate()?;
            }
            let mut row = [0u32; PPO_ROW_WORDS];
            Self::pack_target(&mut row, target);
            packed.push(row);
        }
        let (_, queue) = session.backend().offline_training_device_queue()?;
        for (i, row) in packed.iter().enumerate() {
            queue.write_buffer(&self.rows, ((i * PPO_ROW_WORDS + 53) * 4) as u64, bytemuck::cast_slice(&row[53..61]));
        }
        let labeled = targets.iter().filter(|t| t.is_labeled()).count() as u32;
        queue.write_buffer(&self.header, 15 * 4, bytemuck::cast_slice(&[coefficient.to_bits(), labeled]));
        self.imitation_ready = true;
        Ok(())
    }

    fn pack_target(row: &mut [u32], target: &ImitationTarget) {
        for (f, mask) in std::iter::once(target.representative).chain(target.motors).enumerate() {
            if let Some(m) = mask {
                row[53 + f] = m;
                row[60] |= 1 << f;
            }
        }
    }

    pub fn encode_imitation(&self, encoder: &mut CommandEncoder, add_to_ppo: bool) -> Result<(), TrainingError> {
        if !self.imitation_ready || (add_to_ppo && !self.objective_ready) {
            return Err(invalid());
        }
        self.dispatch(
            encoder,
            if add_to_ppo { &self.imitation_add } else { &self.imitation_replace },
            self.sample_count.div_ceil(64),
        );
        Ok(())
    }

    pub fn encode_clear_value_accumulation(&self, encoder: &mut CommandEncoder) {
        self.dispatch(encoder, &self.value_accum_clear, (self.feature_count + 1).div_ceil(64));
    }

    pub fn encode_accumulate_value_gradients(
        &self,
        session: &GpuAuthoritativeSession,
        encoder: &mut CommandEncoder,
        scale: f32,
    ) -> Result<(), TrainingError> {
        if !self.objective_ready || !scale.is_finite() || scale <= 0.0 {
            return Err(invalid());
        }
        let (_, queue) = session.backend().offline_training_device_queue()?;
        queue.write_buffer(&self.header, 19 * 4, bytemuck::bytes_of(&scale));
        self.dispatch(encoder, &self.value_accum_add, (self.feature_count + 1).div_ceil(64));
        Ok(())
    }

    pub fn encode_finish_value_accumulation(
        &self,
        session: &GpuAuthoritativeSession,
        encoder: &mut CommandEncoder,
        mean_kl: f32,
    ) -> Result<(), TrainingError> {
        if !mean_kl.is_finite() || mean_kl < 0.0 {
            return Err(invalid());
        }
        let (_, queue) = session.backend().offline_training_device_queue()?;
        queue.write_buffer(&self.header, 17 * 4, bytemuck::cast_slice(&[1u32, mean_kl.to_bits()]));
        self.dispatch(encoder, &self.value_accum_finish, (self.feature_count + 1).div_ceil(64));
        self.dispatch(encoder, &self.value_preflight, 1);
        Ok(())
    }

    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output
    }
    pub fn value_head_buffer(&self) -> &wgpu::Buffer {
        &self.value_head
    }
    pub fn adjoint_bytes(&self) -> Range<u64> {
        0..u64::from(self.sample_count) * 32 * 4
    }
    pub fn metric_bytes(&self) -> Range<u64> {
        let s = u64::from(self.capacity) * 32 * 4;
        s..s + u64::from(self.sample_count) * PPO_METRIC_WORDS as u64 * 4
    }
    pub fn value_bytes(&self) -> Range<u64> {
        let s = u64::from(self.capacity) * 40 * 4;
        s..s + u64::from(self.sample_count) * 4
    }
    pub fn value_preflight_bytes(&self) -> Range<u64> {
        let s = u64::from(self.capacity) * 41 * 4;
        s..s + 4
    }
    pub fn imitation_metric_bytes(&self) -> Range<u64> {
        let s = (u64::from(self.capacity) * 41 + 1) * 4;
        s..s + u64::from(self.sample_count) * 16
    }

    fn dispatch(&self, encoder: &mut CommandEncoder, pipeline: &wgpu::ComputePipeline, groups: u32) {
        gpu_util::dispatch_compute(encoder, pipeline, &self.bind_group, &[], [groups, 1, 1], "foundation-ppo");
    }

    fn read_f32(
        &self,
        session: &GpuAuthoritativeSession,
        src: &wgpu::Buffer,
        range: Range<u64>,
    ) -> Result<Vec<f32>, TrainingError> {
        self.staging.borrow_mut().read_session_f32(session, src, range)
    }
}

pub fn ppo_mean_kl(metrics: &[f32]) -> Result<f32, TrainingError> {
    if metrics.is_empty()
        || !metrics.len().is_multiple_of(PPO_METRIC_WORDS)
        || !metrics.iter().all(|v| v.is_finite())
        || metrics.as_chunks::<PPO_METRIC_WORDS>().0.iter().any(|r| r[7] != 1.0)
    {
        return Err(TrainingError::MalformedReadback);
    }
    let rows = metrics.as_chunks::<PPO_METRIC_WORDS>().0;
    let mean = rows.iter().map(|r| r[1] as f64).sum::<f64>() / rows.len() as f64;
    if mean < 0.0 || !(mean as f32).is_finite() {
        return Err(TrainingError::MalformedReadback);
    }
    Ok(mean as f32)
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PpoValueHeadCheckpoint {
    pub feature_count: u32,
    pub optimizer_step: u32,
    pub parameters: Vec<f32>,
    pub last_updated_policy_version: Option<u64>,
}

impl PpoValueHeadCheckpoint {
    fn validate(&self) -> Result<(), TrainingError> {
        let width = self.feature_count as usize + 1;
        if self.feature_count == 0
            || self.parameters.len() != width * 3
            || !self.parameters.iter().all(|v| v.is_finite())
            || self.parameters[width * 2..].iter().any(|v| *v < 0.0)
        {
            return Err(invalid());
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct PpoTrainingState {
    objective: Option<PpoGpuObjective>,
    pending_restore: Option<PpoValueHeadCheckpoint>,
    value_optimizer_step: u32,
    last_updated_policy_version: Option<u64>,
}

impl PpoTrainingState {
    pub fn from_checkpoint(checkpoint: PpoValueHeadCheckpoint) -> Result<Self, TrainingError> {
        checkpoint.validate()?;
        Ok(Self {
            value_optimizer_step: checkpoint.optimizer_step,
            last_updated_policy_version: checkpoint.last_updated_policy_version,
            pending_restore: Some(checkpoint),
            objective: None,
        })
    }

    pub fn prepare_for_replay(&mut self, trainer: &FoundationTrainer) -> Result<(), TrainingError> {
        let cap = (trainer.replay_all_rows()?.len() as u32).max(MAX_TRAINING_SEQUENCE_TICKS as u32);
        let features = trainer.phenotype().neuron_count();
        if let Some(cp) = &self.pending_restore {
            cp.validate()?;
            if cp.feature_count != features {
                return Err(invalid());
            }
        }
        if let Some(obj) = &mut self.objective {
            if obj.feature_count != features {
                return Err(invalid());
            }
            obj.ensure_capacity_and_rebind(
                trainer.session(),
                trainer.replay_output_buffer(),
                trainer.replay_state_buffer(),
                cap,
                true,
            )?;
        } else {
            self.objective = Some(PpoGpuObjective::new(
                trainer.session(),
                trainer.replay_output_buffer(),
                trainer.replay_state_buffer(),
                features,
                cap,
            )?);
        }
        if let Some(cp) = self.pending_restore.take() {
            let (_, queue) = trainer.session().backend().offline_training_device_queue()?;
            queue.write_buffer(
                &self.objective.as_ref().ok_or_else(invalid)?.value_head,
                0,
                bytemuck::cast_slice(&cp.parameters),
            );
        }
        Ok(())
    }

    pub fn predict_values(
        &mut self,
        trainer: &mut FoundationTrainer,
        sequence: &TrainingSequence,
    ) -> Result<Vec<f32>, TrainingError> {
        trainer.prepare_replay(sequence)?;
        self.predict_prepared_values(trainer)
    }

    pub fn predict_values_batch(
        &mut self,
        trainer: &mut FoundationTrainer,
        sequences: &[&TrainingSequence],
        initial_kvs: &[&[f32]],
    ) -> Result<Vec<f32>, TrainingError> {
        trainer.prepare_replay_batch_with_vnext_kvs(sequences, Some(initial_kvs))?;
        self.predict_prepared_values(trainer)
    }

    fn predict_prepared_values(&mut self, trainer: &FoundationTrainer) -> Result<Vec<f32>, TrainingError> {
        self.prepare_for_replay(trainer)?;
        let offsets: Vec<u32> = trainer.replay_all_rows()?.iter().map(|r| r.features_word_offset).collect();
        let obj = self.objective.as_mut().ok_or_else(invalid)?;
        obj.upload_value_features(trainer.session(), &offsets)?;
        let mut enc = new_encoder(trainer.session(), "ppo-frozen-value-predictions")?;
        trainer.encode_replay_forward(&mut enc)?;
        obj.encode_value_predictions(&mut enc)?;
        submit(trainer.session(), enc)?;
        let values = obj.read_f32(trainer.session(), &obj.output, obj.value_bytes())?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err(TrainingError::MalformedReadback);
        }
        Ok(values)
    }

    pub fn objective_mut(&mut self) -> Result<&mut PpoGpuObjective, TrainingError> {
        self.objective.as_mut().ok_or_else(invalid)
    }

    pub fn checkpoint(&self, session: &GpuAuthoritativeSession) -> Result<PpoValueHeadCheckpoint, TrainingError> {
        if let Some(cp) = &self.pending_restore {
            return Ok(cp.clone());
        }
        let obj = self.objective.as_ref().ok_or_else(invalid)?;
        let parameters = obj.read_f32(session, &obj.value_head, 0..(u64::from(obj.feature_count) + 1) * 12)?;
        let cp = PpoValueHeadCheckpoint {
            feature_count: obj.feature_count,
            optimizer_step: self.value_optimizer_step,
            parameters,
            last_updated_policy_version: self.last_updated_policy_version,
        };
        cp.validate()?;
        Ok(cp)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PpoUpdateReceipt {
    pub collection_policy_version: u64,
    pub completed_epochs: u32,
    pub stopped_for_kl: bool,
    pub mean_kl_before_updates: Vec<f32>,
    pub actor_optimizer_step: u32,
    pub value_optimizer_step: u32,
}

#[derive(Debug, Clone)]
pub struct PpoTrainingWindow {
    pub sequence: TrainingSequence,
    pub batch: PpoBatch,
    pub auxiliary: Option<(Vec<ImitationTarget>, f32)>,
    pub speech_targets: Vec<Option<ReplaySpeechTarget>>,
}

pub fn train_recurrent_ppo(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    sequence: &TrainingSequence,
    batch: &PpoBatch,
    config: PpoConfig,
    collection_policy_version: u64,
) -> Result<PpoUpdateReceipt, TrainingError> {
    train_recurrent_ppo_cohort(
        trainer,
        state,
        1,
        1,
        |_| {
            Ok(PpoTrainingWindow {
                sequence: sequence.clone(),
                batch: batch.clone(),
                auxiliary: None,
                speech_targets: vec![None; sequence.ticks.len()],
            })
        },
        config,
        collection_policy_version,
    )
}

pub(crate) fn auxiliary_batch_scale(samples: usize, total_samples: usize, labels: usize, total_labels: usize) -> f32 {
    if labels == 0 || total_labels == 0 {
        return 0.0;
    }
    (labels as f64 * total_samples as f64 / (total_labels as f64 * samples as f64)) as f32
}

pub(crate) fn auxiliary_label_count(w: &PpoTrainingWindow) -> usize {
    w.auxiliary.as_ref().map_or(0, |(t, _)| t.iter().filter(|x| x.is_labeled()).count())
}

pub fn train_recurrent_ppo_cohort<F>(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    window_count: usize,
    effective_batch_size: usize,
    load_window: F,
    config: PpoConfig,
    collection_policy_version: u64,
) -> Result<PpoUpdateReceipt, TrainingError>
where
    F: FnMut(usize) -> Result<PpoTrainingWindow, TrainingError>,
{
    train_ppo_cohort(
        trainer,
        state,
        window_count,
        effective_batch_size,
        load_window,
        config,
        collection_policy_version,
        None,
    )
}

pub fn train_recurrent_ppo_cohort_with_windows<F, W>(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    window_count: usize,
    effective_batch_size: usize,
    load_window: F,
    config: PpoConfig,
    collection_policy_version: u64,
) -> Result<PpoUpdateReceipt, TrainingError>
where
    F: FnMut(usize) -> Result<W, TrainingError>,
    W: Borrow<PpoTrainingWindow>,
{
    train_ppo_cohort(
        trainer,
        state,
        window_count,
        effective_batch_size,
        load_window,
        config,
        collection_policy_version,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn train_recurrent_ppo_batched(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    windows: &[PpoTrainingWindow],
    effective_batch_size: usize,
    initial_kvs: &[&[f32]],
    replay_width: usize,
    config: PpoConfig,
    collection_policy_version: u64,
) -> Result<PpoUpdateReceipt, TrainingError> {
    if initial_kvs.len() != windows.len()
        || !(1..=64).contains(&replay_width)
        || windows.iter().any(|w| w.auxiliary.is_some() || w.speech_targets.iter().any(Option::is_some))
    {
        return Err(invalid());
    }
    train_ppo_cohort(
        trainer,
        state,
        windows.len(),
        effective_batch_size,
        |i| Ok(&windows[i]),
        config,
        collection_policy_version,
        Some((replay_width, initial_kvs)),
    )
}

#[allow(clippy::too_many_arguments)]
fn train_ppo_cohort<F, W>(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    window_count: usize,
    effective_batch_size: usize,
    mut load_window: F,
    config: PpoConfig,
    collection_policy_version: u64,
    batched_replay: Option<(usize, &[&[f32]])>,
) -> Result<PpoUpdateReceipt, TrainingError>
where
    F: FnMut(usize) -> Result<W, TrainingError>,
    W: Borrow<PpoTrainingWindow>,
{
    config.validate()?;
    if window_count == 0
        || effective_batch_size == 0
        || effective_batch_size > 64
        || state.last_updated_policy_version.is_some_and(|v| collection_policy_version <= v)
    {
        return Err(invalid());
    }
    let (mut counts, mut label_counts) = (Vec::with_capacity(window_count), Vec::with_capacity(window_count));
    let replay_width = batched_replay.map_or(1, |(w, _)| w);
    for start in (0..window_count).step_by(replay_width) {
        let end = (start + replay_width).min(window_count);
        let loaded: Vec<_> = (start..end).map(&mut load_window).collect::<Result<_, _>>()?;
        let windows: Vec<_> = loaded.iter().map(Borrow::borrow).collect();
        let metrics = evaluate_ppo_group(
            trainer,
            state,
            &windows,
            batched_replay.map(|(_, kvs)| &kvs[start..end]),
            config,
            collection_policy_version,
            1.0,
        )?;
        if metrics
            .as_chunks::<PPO_METRIC_WORDS>()
            .0
            .iter()
            .zip(windows.iter().flat_map(|w| w.batch.transitions()))
            .any(|(row, old)| (row[0] - old.action.old_joint_log_probability).abs() > 1.0e-2)
        {
            return Err(invalid());
        }
        counts.extend(windows.iter().map(|w| w.batch.len()));
        label_counts.extend(windows.iter().map(|w| auxiliary_label_count(w)));
    }
    let mut receipt = PpoUpdateReceipt {
        collection_policy_version,
        completed_epochs: 0,
        stopped_for_kl: false,
        mean_kl_before_updates: Vec::new(),
        actor_optimizer_step: trainer.optimizer_step(),
        value_optimizer_step: state.value_optimizer_step,
    };
    for _ in 0..config.epochs {
        for start in (0..window_count).step_by(effective_batch_size) {
            let end = (start + effective_batch_size).min(window_count);
            let samples: usize = counts[start..end].iter().sum();
            let labels: usize = label_counts[start..end].iter().sum();
            trainer.begin_gradient_accumulation((end - start).div_ceil(replay_width) as u32)?;
            let res = (|| -> Result<bool, TrainingError> {
                let mut mean_kl = 0.0_f64;
                for idx in (start..end).step_by(replay_width) {
                    let g_end = (idx + replay_width).min(end);
                    let loaded: Vec<_> = (idx..g_end).map(&mut load_window).collect::<Result<_, _>>()?;
                    let windows: Vec<_> = loaded.iter().map(Borrow::borrow).collect();
                    if (idx..g_end)
                        .zip(&windows)
                        .any(|(i, w)| w.batch.len() != counts[i] || auxiliary_label_count(w) != label_counts[i])
                    {
                        return Err(invalid());
                    }
                    let sc: usize = counts[idx..g_end].iter().sum();
                    let metrics = evaluate_ppo_group(
                        trainer,
                        state,
                        &windows,
                        batched_replay.map(|(_, kvs)| &kvs[idx..g_end]),
                        config,
                        collection_policy_version,
                        auxiliary_batch_scale(sc, samples, label_counts[idx], labels),
                    )?;
                    let scale = sc as f32 / samples as f32;
                    mean_kl += f64::from(ppo_mean_kl(&metrics)?) * sc as f64 / samples as f64;
                    let obj = state.objective.as_ref().ok_or_else(invalid)?;
                    let mut enc = new_encoder(trainer.session(), "ppo-accumulate")?;
                    if idx == start {
                        obj.encode_clear_value_accumulation(&mut enc);
                    }
                    obj.encode_accumulate_value_gradients(trainer.session(), &mut enc, scale)?;
                    trainer.accumulate_replay_gradients(enc, &obj.output, 0, scale)?;
                }
                let mean_kl = mean_kl as f32;
                if !mean_kl.is_finite() {
                    return Err(TrainingError::MalformedReadback);
                }
                receipt.mean_kl_before_updates.push(mean_kl);
                if mean_kl > config.target_kl {
                    receipt.stopped_for_kl = true;
                    return Ok(false);
                }
                let obj = state.objective.as_ref().ok_or_else(invalid)?;
                let mut enc = new_encoder(trainer.session(), "ppo-value-batch-preflight")?;
                obj.encode_finish_value_accumulation(trainer.session(), &mut enc, mean_kl)?;
                submit(trainer.session(), enc)?;
                if obj.read_f32(trainer.session(), &obj.output, obj.value_preflight_bytes())?.as_slice() != [1.0] {
                    return Err(TrainingError::MalformedReadback);
                }
                receipt.actor_optimizer_step = apply_ppo_batch_update(
                    trainer,
                    config.value_coefficient > 0.0,
                    |tr| {
                        let (dev, _) = tr.session().backend().offline_training_device_queue()?;
                        let backup = gpu_util::zero_buffer(
                            dev,
                            "ppo-value-rollback",
                            obj.value_head.size(),
                            BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                        );
                        let mut enc = new_encoder(tr.session(), "ppo-effective-batch-update")?;
                        enc.copy_buffer_to_buffer(&obj.value_head, 0, &backup, 0, backup.size());
                        submit(tr.session(), enc)?;
                        Ok(backup)
                    },
                    |tr, en| {
                        let mut enc = new_encoder(tr.session(), "ppo-effective-batch-apply")?;
                        obj.encode_value_update_if_enabled(&mut enc, en)?;
                        Ok(enc)
                    },
                    |tr, enc| tr.apply_accumulated_gradients(enc),
                    |tr, backup| {
                        let mut rb = new_encoder(tr.session(), "ppo-value-rollback")?;
                        rb.copy_buffer_to_buffer(&backup, 0, &obj.value_head, 0, backup.size());
                        submit(tr.session(), rb)?;
                        let (dev, _) = tr.session().backend().offline_training_device_queue()?;
                        dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
                            .map_err(|_| TrainingError::GpuSubmission)?;
                        Ok(())
                    },
                )?;
                if config.value_coefficient > 0.0 {
                    state.value_optimizer_step += 1;
                }
                state.last_updated_policy_version = Some(collection_policy_version);
                receipt.value_optimizer_step = state.value_optimizer_step;
                Ok(true)
            })();
            match res {
                Ok(true) => {}
                Ok(false) => {
                    trainer.cancel_gradient_accumulation();
                    return Ok(receipt);
                }
                Err(e) => {
                    trainer.cancel_gradient_accumulation();
                    return Err(e);
                }
            }
        }
        receipt.completed_epochs += 1;
    }
    Ok(receipt)
}

fn apply_ppo_batch_update<C, B, E>(
    context: &mut C,
    enabled: bool,
    backup_value: impl FnOnce(&C) -> Result<B, TrainingError>,
    prepare_encoder: impl FnOnce(&C, bool) -> Result<E, TrainingError>,
    apply_actor: impl FnOnce(&mut C, E) -> Result<u32, TrainingError>,
    restore_value: impl FnOnce(&C, B) -> Result<(), TrainingError>,
) -> Result<u32, TrainingError> {
    let backup = if enabled { Some(backup_value(context)?) } else { None };
    let encoder = prepare_encoder(context, enabled)?;
    match apply_actor(context, encoder) {
        Ok(step) => Ok(step),
        Err(error) => {
            if let Some(backup) = backup {
                restore_value(context, backup)?;
            }
            Err(error)
        }
    }
}

fn value_update_dispatch_enabled(ready: bool, enabled: bool) -> Result<bool, TrainingError> {
    if !ready {
        return Err(invalid());
    }
    Ok(enabled)
}

fn evaluate_ppo_group(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    windows: &[&PpoTrainingWindow],
    initial_kvs: Option<&[&[f32]]>,
    config: PpoConfig,
    version: u64,
    auxiliary_scale: f32,
) -> Result<Vec<f32>, TrainingError> {
    for w in windows {
        let active = w.sequence.ticks.get(w.sequence.burn_in_ticks..).ok_or_else(invalid)?;
        if !w.batch.matches_replay_rows(active.iter().map(|t| t.candidates.len())) {
            return Err(invalid());
        }
    }
    let first = windows.first().ok_or_else(invalid)?;
    if let Some(kvs) = initial_kvs {
        let seqs: Vec<_> = windows.iter().map(|w| &w.sequence).collect();
        trainer.prepare_replay_batch_with_vnext_kvs(&seqs, Some(kvs))?;
    } else {
        trainer.prepare_replay(&first.sequence)?;
        trainer.upload_replay_speech_targets(&first.speech_targets)?;
    }
    state.prepare_for_replay(trainer)?;
    let replay = trainer.replay_rows()?;
    let next_step = state.value_optimizer_step.checked_add(1).ok_or_else(invalid)?;
    let obj = state.objective.as_mut().ok_or_else(invalid)?;
    let batches: Vec<_> = windows.iter().map(|w| &w.batch).collect();
    obj.upload_batches(trainer.session(), &batches, &replay, config, next_step, version)?;
    if let Some((targets, coeff)) = &first.auxiliary {
        obj.upload_auxiliary_targets(trainer.session(), &first.batch, targets, *coeff * auxiliary_scale)?;
    }
    let mut enc = new_encoder(trainer.session(), "ppo-replay-objective")?;
    trainer.encode_replay_forward(&mut enc)?;
    obj.encode_evaluate(&mut enc)?;
    if first.auxiliary.is_some() {
        obj.encode_imitation(&mut enc, true)?;
    }
    submit(trainer.session(), enc)?;
    let range = obj.metric_bytes().start..if first.auxiliary.is_some() {
        obj.imitation_metric_bytes().end
    } else {
        obj.metric_bytes().end
    };
    let data = obj.read_f32(trainer.session(), &obj.output, range)?;
    let metrics = data[..replay.len() * PPO_METRIC_WORDS].to_vec();
    ppo_mean_kl(&metrics)?;
    if first.auxiliary.is_some() {
        let off = ((obj.imitation_metric_bytes().start - obj.metric_bytes().start) / 4) as usize;
        imitation_mean_loss(&data[off..])?;
    }
    Ok(metrics)
}

#[derive(Debug, Clone)]
pub struct ImitationTrainingWindow {
    pub sequence: TrainingSequence,
    pub examples: Vec<ImitationExample>,
    pub speech_targets: Vec<Option<ReplaySpeechTarget>>,
    pub episode_weight: f32,
}

#[derive(Debug, Default)]
pub struct ImitationTrainingDiagnostics {
    pub action_losses: Vec<f32>,
    pub speech_payload_losses: Vec<ReplaySpeechPayloadDiagnostics>,
}

#[allow(clippy::too_many_arguments)]
pub fn train_recurrent_imitation<F>(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    window_count: usize,
    effective_batch_size: usize,
    epochs: u32,
    temperature: f32,
    coefficient: f32,
    load_window: F,
) -> Result<Vec<f32>, TrainingError>
where
    F: FnMut(usize) -> Result<ImitationTrainingWindow, TrainingError>,
{
    Ok(train_recurrent_imitation_inner(
        trainer,
        state,
        window_count,
        effective_batch_size,
        epochs,
        temperature,
        coefficient,
        load_window,
        false,
    )?
    .action_losses)
}

#[allow(clippy::too_many_arguments)]
pub fn train_recurrent_imitation_with_diagnostics<F>(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    window_count: usize,
    effective_batch_size: usize,
    epochs: u32,
    temperature: f32,
    coefficient: f32,
    load_window: F,
) -> Result<ImitationTrainingDiagnostics, TrainingError>
where
    F: FnMut(usize) -> Result<ImitationTrainingWindow, TrainingError>,
{
    train_recurrent_imitation_inner(
        trainer,
        state,
        window_count,
        effective_batch_size,
        epochs,
        temperature,
        coefficient,
        load_window,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn train_recurrent_imitation_inner<F>(
    trainer: &mut FoundationTrainer,
    state: &mut PpoTrainingState,
    window_count: usize,
    effective_batch_size: usize,
    epochs: u32,
    temperature: f32,
    coefficient: f32,
    mut load_window: F,
    speech_diagnostics: bool,
) -> Result<ImitationTrainingDiagnostics, TrainingError>
where
    F: FnMut(usize) -> Result<ImitationTrainingWindow, TrainingError>,
{
    if window_count == 0
        || effective_batch_size == 0
        || effective_batch_size > 64
        || epochs == 0
        || !temperature.is_finite()
        || temperature <= 0.0
        || !coefficient.is_finite()
        || coefficient <= 0.0
    {
        return Err(invalid());
    }
    let mut diag = ImitationTrainingDiagnostics::default();
    for _ in 0..epochs {
        for start in (0..window_count).step_by(effective_batch_size) {
            let end = (start + effective_batch_size).min(window_count);
            let counts: Vec<_> = (start..end)
                .map(|i| load_window(i).map(|w| (w.examples.len(), w.episode_weight)))
                .collect::<Result<_, _>>()?;
            if counts.iter().any(|(c, w)| *c == 0 || !w.is_finite() || *w <= 0.0) {
                return Err(invalid());
            }
            trainer.begin_gradient_accumulation((end - start) as u32)?;
            let res = (|| -> Result<(), TrainingError> {
                let (mut loss, mut lw) = (0.0_f64, 0.0_f64);
                let mut speech = ReplaySpeechPayloadDiagnostics::default();
                for i in start..end {
                    let w = load_window(i)?;
                    if (w.examples.len(), w.episode_weight) != counts[i - start] {
                        return Err(invalid());
                    }
                    trainer.prepare_replay(&w.sequence)?;
                    trainer.upload_replay_speech_targets(&w.speech_targets)?;
                    state.prepare_for_replay(trainer)?;
                    let obj = state.objective.as_mut().ok_or_else(invalid)?;
                    obj.upload_imitation(
                        trainer.session(),
                        &w.examples,
                        &trainer.replay_rows()?,
                        temperature,
                        coefficient,
                    )?;
                    let mut enc = new_encoder(trainer.session(), "imitation-replay-objective")?;
                    trainer.encode_replay_forward(&mut enc)?;
                    obj.encode_imitation(&mut enc, false)?;
                    submit(trainer.session(), enc)?;
                    let metrics = obj.read_f32(trainer.session(), &obj.output, obj.imitation_metric_bytes())?;
                    let ew = f64::from(w.episode_weight);
                    loss += f64::from(imitation_mean_loss(&metrics)?) * ew;
                    lw += ew;
                    if speech_diagnostics {
                        let m = trainer.read_replay_speech_diagnostics(&w.speech_targets)?;
                        speech.positive_loss += m.positive_loss * ew;
                        speech.silence_loss += m.silence_loss * ew;
                        speech.positive_label_rows += m.positive_label_rows;
                        speech.silence_label_rows += m.silence_label_rows;
                        speech.positive_token_steps += m.positive_token_steps;
                    }
                    let enc = new_encoder(trainer.session(), "imitation-accumulate")?;
                    trainer.accumulate_replay_gradients(
                        enc,
                        &obj.output,
                        0,
                        w.episode_weight / effective_batch_size as f32,
                    )?;
                }
                let enc = new_encoder(trainer.session(), "imitation-effective-batch-update")?;
                trainer.apply_accumulated_gradients(enc)?;
                diag.action_losses.push((loss / lw) as f32);
                if speech_diagnostics {
                    speech.positive_loss /= lw;
                    speech.silence_loss /= lw;
                    diag.speech_payload_losses.push(speech);
                }
                Ok(())
            })();
            if let Err(e) = res {
                trainer.cancel_gradient_accumulation();
                return Err(e);
            }
        }
    }
    Ok(diag)
}

pub fn imitation_mean_loss(metrics: &[f32]) -> Result<f32, TrainingError> {
    if metrics.is_empty()
        || !metrics.len().is_multiple_of(4)
        || !metrics.iter().all(|x| x.is_finite())
        || metrics.as_chunks::<4>().0.iter().any(|r| r[3] != 1.0 && *r != [0.0, 0.0, 0.0, 2.0])
    {
        return Err(TrainingError::MalformedReadback);
    }
    let rows = metrics.as_chunks::<4>().0;
    let labeled = rows.iter().filter(|r| r[3] == 1.0).count();
    if labeled == 0 {
        return Ok(0.0);
    }
    let loss = rows.iter().map(|r| f64::from(r[1])).sum::<f64>() / labeled as f64;
    if !(loss as f32).is_finite() {
        return Err(TrainingError::MalformedReadback);
    }
    Ok(loss as f32)
}

fn new_encoder(session: &GpuAuthoritativeSession, label: &str) -> Result<CommandEncoder, TrainingError> {
    let (device, _) = session.backend().offline_training_device_queue()?;
    Ok(device.create_command_encoder(&CommandEncoderDescriptor { label: Some(label) }))
}

fn submit(session: &GpuAuthoritativeSession, encoder: CommandEncoder) -> Result<(), TrainingError> {
    let (_, queue) = session.backend().offline_training_device_queue()?;
    queue.submit(Some(encoder.finish()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_action_and_rollout_preserve_masks_boundaries_and_policy_version() {
        for count in [1, PPO_MAX_CANDIDATES] {
            for slot in 0..PPO_MOTOR_SLOTS {
                for cand in [0, count - 1] {
                    let mut a = PpoJointAction {
                        candidate_count: count as u16,
                        representative_mask: u32::MAX >> (32 - count),
                        motor_masks: [0; PPO_MOTOR_SLOTS],
                        representative: (count - 1) as u16,
                        forced_slots: vec![None; count],
                        motor_candidates: [None; PPO_MOTOR_SLOTS],
                        old_joint_log_probability: 0.0,
                        temperature: 1.0,
                    };
                    a.forced_slots[cand] = Some(slot as u8);
                    a.motor_masks[slot] = 1 << cand;
                    a.motor_candidates[slot] = Some(cand as u16);
                    a.validate(1.0).unwrap();
                    a.forced_slots[cand] = Some(((slot + 1) % PPO_MOTOR_SLOTS) as u8);
                    assert!(a.validate(1.0).is_err());
                }
            }
        }
        let cfg = PpoConfig::default();
        let a = PpoJointAction {
            candidate_count: 1,
            representative_mask: 1,
            motor_masks: [0; 6],
            representative: 0,
            forced_slots: vec![Some(4)],
            motor_candidates: [None, None, None, None, Some(0), None],
            old_joint_log_probability: 0.0,
            temperature: 1.0,
        };
        let ex = ImitationExample {
            candidate_count: 3,
            representative_mask: 7,
            motor_masks: [1, 0, 2, 0, 0, 0],
            forced_slots: vec![Some(0), Some(2), Some(4)],
            target: ImitationTarget { representative: None, motors: [None, None, Some(2), None, None, None] },
        };
        ex.validate().unwrap();
        let mut unlab = ex.clone();
        unlab.target = ImitationTarget::unlabeled();
        assert!(unlab.validate().is_err());
        let tr = vec![
            PpoTransition {
                policy_version: 7,
                trajectory_id: 1,
                step: 0,
                action: a.clone(),
                reward: 1.0,
                old_value: 2.0,
                next_value: 4.0,
                elapsed_seconds: 60.0,
                boundary: PpoBoundary::Continuing,
            },
            PpoTransition {
                policy_version: 7,
                trajectory_id: 1,
                step: 1,
                action: a.clone(),
                reward: 3.0,
                old_value: 4.0,
                next_value: 8.0,
                elapsed_seconds: 60.0,
                boundary: PpoBoundary::Truncated,
            },
            PpoTransition {
                policy_version: 7,
                trajectory_id: 2,
                step: 0,
                action: a,
                reward: 5.0,
                old_value: 6.0,
                next_value: 0.0,
                elapsed_seconds: 60.0,
                boundary: PpoBoundary::Terminated,
            },
        ];
        let batch = PpoBatch::from_rollout(7, tr.clone(), cfg).unwrap();
        assert_eq!(batch.advantages(), &[1.0234375, 3.0, -1.0]);
        assert_eq!(batch.returns(), &[3.0234375, 7.0, 5.0]);
        assert!(batch.window(0..2).unwrap().matches_replay_rows([1, 1].into_iter()));
        assert!(batch.validate_policy_version(8).is_err());
        let mut bad = tr;
        bad[2].boundary = PpoBoundary::Continuing;
        assert!(PpoBatch::from_rollout(7, bad, cfg).is_err());
    }

    #[test]
    fn positive_value_update_retains_backup_apply_and_actor_failure_restore_order() {
        for fail_actor in [false, true] {
            let ops = RefCell::new(Vec::<&'static str>::new());
            let val = RefCell::new([1.0_f32.to_bits(), (-0.0_f32).to_bits(), 2, 3]);
            let mut age = 17_u32;
            let res = apply_ppo_batch_update(
                &mut age,
                true,
                |_| {
                    ops.borrow_mut().push("backup");
                    Ok(*val.borrow())
                },
                |_, en| {
                    ops.borrow_mut().push("prepare");
                    value_update_dispatch_enabled(true, en)
                },
                |age, disp| {
                    ops.borrow_mut().push("actor");
                    if disp {
                        val.borrow_mut()[0] ^= 1;
                    }
                    if fail_actor {
                        return Err(TrainingError::MalformedReadback);
                    }
                    *age += 1;
                    Ok(*age)
                },
                |_, bk| {
                    ops.borrow_mut().push("restore");
                    *val.borrow_mut() = bk;
                    Ok(())
                },
            );
            if fail_actor {
                assert!(res.is_err());
                assert_eq!(*ops.borrow(), ["backup", "prepare", "actor", "restore"]);
                assert_eq!(val.borrow()[0], 1.0_f32.to_bits());
                assert_eq!(age, 17);
            } else {
                assert_eq!(res.unwrap(), 18);
                assert_eq!(*ops.borrow(), ["backup", "prepare", "actor"]);
                assert_ne!(val.borrow()[0], 1.0_f32.to_bits());
            }
        }
    }
}

//! Offline-only production-graph WGSL trainer implementation.

mod checkpoint_readback;

#[cfg(test)]
use alife_core::ProjectionType;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::{Mutex, OnceLock};

use alife_core::{
    BrainCapacityClass, BrainPhenotype, CompiledSynapseKind, FoundationWeightAsset, ScaffoldContractError,
    SpeechDecoderLayoutV1, TrainingStageManifest, VNextNeuralConfig, MAX_ACTION_CANDIDATES, MAX_STRUCTURAL_EDGES,
    VNEXT_KV_LEN,
};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuHardwareReceipt, GpuRuntimeProfile};
use alife_runtime::{GpuAuthoritativeSession, GpuSessionConsumerKind};
use wgpu::{BufferUsages, CommandEncoder, CommandEncoderDescriptor};

use crate::{
    gpu_util, AdamWConfig, FoundationTrainerCheckpoint, PpoReplayRow, ReplaySpeechPayloadDiagnostics,
    ReplaySpeechTarget, StageTrainableMask, TrainingError, TrainingGradientProbe, TrainingReplayEvaluation,
    TrainingSequence, VNextReplayContext, CANDIDATE_RECORD_WORDS,
};

const TRAINER_SCHEMA_VERSION: u32 = 1;
const CANDIDATE_FEATURE_COUNT: u32 = 24;
const HEADER_WORDS: usize = 128;
const HEADER_BYTES: u64 = (HEADER_WORDS * 4) as u64;
const READBACK_BYTES: u64 = 16;
const WORKGROUP_SIZE: u32 = 64;
const TRAINER_WGSL: &str = include_str!("../shaders/foundation_train.wgsl");

#[derive(Debug, Default, Clone, Copy)]
struct PackedLayout {
    ticks: u32,
    microsteps: u32,
    replay: bool,
    candidate_capacity: u32,
    context: u32,
    route_count: u32,
    dendritic_offsets: u32,
    dendritic_branches: u32,
    dendritic_inputs: u32,
    dendritic_source_offsets: u32,
    dendritic_source_branches: u32,
    initial: u32,
    activity_ema: u32,
    adjoints: u32,
    decoder_offsets: u32,
    decoder_ids: u32,
    memory_gain: f32,
    burn_in_steps: u32,
    memory_raw: u32,
    cognitive_raw: u32,
    accumulated_weights: u32,
    gradient_scale: f32,
    target_offsets: u32,
    incoming_ids: u32,
    source_offsets: u32,
    outgoing_ids: u32,
    synapse_records: u32,
    dynamics: u32,
    family_biases: u32,
    inputs: u32,
    targets: u32,
    target_weights: u32,
    candidate_records: u32,
    activations: u32,
    metabolic: u32,
    activation_gradients: u32,
    metabolic_gradients: u32,
    deltas: u32,
    weight_gradients: u32,
    candidate_logits: u32,
    speech_logits: u32,
    metrics: u32,
    speech_target_start: u32,
    replay_speech_targets: u32,
    speech_offsets: u32,
    optimizer_v: u32,
    optimizer_age: u32,
    vnext_flags: u32,
    vnext_sparse_target_offsets: u32,
    vnext_sparse_incoming: u32,
    vnext_sparse_source_offsets: u32,
    vnext_sparse_outgoing: u32,
    kv_state: u32,
    kv_initial: u32,
    kv_gradients: u32,
    batch_size: u32,
    shared_weight_deltas: bool,
    shared_weight_deltas_base: u32,
    room_meta_base: u32,
    state_room_stride: u32,
    grad_room_stride: u32,
    output_room_stride: u32,
    training_room_stride: u32,
    speech_deltas: u32,
    total_active_rows: u32,
    state_words: u64,
    gradient_words: u64,
    output_words: u64,
    training_words: u64,
}

impl PackedLayout {
    #[cfg(test)]
    fn refresh_replay_parameters(&mut self, seq: &TrainingSequence, microsteps: u8) {
        self.microsteps = u32::from(microsteps);
        self.burn_in_steps = seq.burn_in_ticks as u32 * u32::from(microsteps);
        self.memory_gain = seq.memory_candidate_gain;
        self.total_active_rows = (seq.ticks.len() - seq.burn_in_ticks) as u32;
    }

    fn kv_enabled(self) -> bool {
        (self.vnext_flags & VNextNeuralConfig::FLAG_KV_SCRATCHPAD) != 0
    }
}

type ReplayShape = (usize, alife_core::DendriticBranchSet, Option<VNextReplayContext>);

fn dendrites_equal(a: &alife_core::DendriticBranchSet, b: &alife_core::DendriticBranchSet) -> bool {
    let (ab, bb) = (a.branches(), b.branches());
    ab.len() == bb.len()
        && ab.iter().zip(bb).all(|(x, y)| {
            x.target == y.target
                && x.threshold.to_bits() == y.threshold.to_bits()
                && x.output_gain.to_bits() == y.output_gain.to_bits()
                && x.inputs.len() == y.inputs.len()
                && x.inputs
                    .iter()
                    .zip(&y.inputs)
                    .all(|(i, j)| i.source == j.source && i.weight.to_bits() == j.weight.to_bits())
        })
}

fn vnext_contexts_shape_equal(a: &Option<VNextReplayContext>, b: &Option<VNextReplayContext>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.config == y.config
                && x.sparse_edges.len() == y.sparse_edges.len()
                && x.sparse_edges
                    .iter()
                    .zip(&y.sparse_edges)
                    .all(|(u, v)| u.0 == v.0 && u.1 == v.1 && u.2.to_bits() == v.2.to_bits())
        }
        _ => false,
    }
}

fn sequence_has_constant_weight_deltas(seq: &TrainingSequence) -> bool {
    let Some(first) = seq.ticks.first() else { return true };
    let expected = &first.effective_weight_offsets;
    seq.ticks[1..].iter().all(|t| {
        t.effective_weight_offsets.len() == expected.len()
            && t.effective_weight_offsets.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits())
    })
}

/// Validates that `next` and `next_asset` are an exact graph/dynamics/learning-coordinate
/// successor of `previous` so Adam moments, per-weight ages, and stage masks remain valid.
pub(crate) fn validate_rebind_phenotype_compatibility(
    previous: &BrainPhenotype,
    next: &BrainPhenotype,
    next_asset: &FoundationWeightAsset,
) -> Result<(), TrainingError> {
    let binding = next.foundation_abi_selection().canonical_v2().ok_or(ScaffoldContractError::PhenotypeCompile)?;
    let compatible = previous.foundation_abi_selection().canonical_v2().is_some()
        && binding.foundation_payload_digest() == Some(next_asset.digest())
        && previous.sensor_profile() == next.sensor_profile()
        && previous.sensor_encoder() == next.sensor_encoder()
        && crate::same_training_coordinates(previous, next);
    if !compatible {
        return Err(ScaffoldContractError::PhenotypeCompile.into());
    }
    Ok(())
}

#[derive(Clone)]
struct TrainerPipelines {
    bind_group_layout: wgpu::BindGroupLayout,
    initialize: wgpu::ComputePipeline,
    forward: wgpu::ComputePipeline,
    forward_kv: wgpu::ComputePipeline,
    candidate_forward: wgpu::ComputePipeline,
    consequence_forward: wgpu::ComputePipeline,
    speech_forward: wgpu::ComputePipeline,
    seed_candidate: wgpu::ComputePipeline,
    seed_speech: wgpu::ComputePipeline,
    backward_local: wgpu::ComputePipeline,
    backward_sources: wgpu::ComputePipeline,
    backward_kv_reads: wgpu::ComputePipeline,
    backward_kv_tick: wgpu::ComputePipeline,
    recurrent_gradients: wgpu::ComputePipeline,
    candidate_gradients: wgpu::ComputePipeline,
    speech_gradients: wgpu::ComputePipeline,
    gradient_norm: wgpu::ComputePipeline,
    validate_adamw: wgpu::ComputePipeline,
    validate_accumulation: wgpu::ComputePipeline,
    accumulate: wgpu::ComputePipeline,
    adamw: wgpu::ComputePipeline,
}

struct TrainerGpuState {
    step_headers: wgpu::Buffer,
    _meta: wgpu::Buffer,
    weights: wgpu::Buffer,
    _optimizer: wgpu::Buffer,
    training: wgpu::Buffer,
    state: wgpu::Buffer,
    gradients: wgpu::Buffer,
    outputs: wgpu::Buffer,
    mask: wgpu::Buffer,
    readback: wgpu::Buffer,
    staging: RefCell<gpu_util::StagingPool>,
    bind_group: wgpu::BindGroup,
    pipelines: TrainerPipelines,
    layout: PackedLayout,
}

/// Owns offline optimizer state beside, but never inside, the shared runtime.
pub struct FoundationTrainer {
    session: GpuAuthoritativeSession,
    phenotype: BrainPhenotype,
    source_foundation: FoundationWeightAsset,
    config: AdamWConfig,
    stage_mask: StageTrainableMask,
    optimizer_step: u32,
    gpu: TrainerGpuState,
    replay_shape: Option<ReplayShape>,
    replay_room_ticks: Vec<u32>,
    replay_room_burn_in_ticks: Vec<u32>,
    vnext_context: Option<VNextReplayContext>,
    accumulated_gradients: wgpu::Buffer,
    accumulation: Option<(u32, u32)>,
    replay_speech_active: bool,
}

impl FoundationTrainer {
    pub fn new_required(
        phenotype: BrainPhenotype,
        source_foundation: FoundationWeightAsset,
        stage_mask: StageTrainableMask,
        config: AdamWConfig,
    ) -> Result<Self, TrainingError> {
        let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
        let session = GpuAuthoritativeSession::new(backend, GpuSessionConsumerKind::Training);
        Self::from_session(session, phenotype, source_foundation, stage_mask, config)
    }

    pub fn from_session(
        session: GpuAuthoritativeSession,
        phenotype: BrainPhenotype,
        source_foundation: FoundationWeightAsset,
        stage_mask: StageTrainableMask,
        config: AdamWConfig,
    ) -> Result<Self, TrainingError> {
        if session.authority().consumer() != GpuSessionConsumerKind::Training {
            return Err(ScaffoldContractError::NeuralBackendUnavailable.into());
        }
        config.validate()?;
        source_foundation.validate_against(&phenotype)?;
        stage_mask.validate_for(&phenotype)?;
        if phenotype.brain_class_id() != BrainCapacityClass::N2048_ID
            || phenotype.projections().iter().any(|p| p.delay_microsteps() != 0)
        {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let (device, _) = session.backend().offline_training_device_queue()?;
        let genetic: Vec<f32> = phenotype.synapses().iter().map(|s| s.genetic_weight()).collect();
        let gpu = TrainerGpuState::new_for_replay_batch_with_vnext(
            device,
            &phenotype,
            &genetic,
            &stage_mask,
            None,
            None,
            None,
            false,
        )?;
        let accumulated_gradients = gpu_util::zero_buffer(
            device,
            "foundation-batch-gradients",
            phenotype.synapses().len() as u64 * 4,
            BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        Ok(Self {
            session,
            phenotype,
            source_foundation,
            config,
            stage_mask,
            optimizer_step: 0,
            gpu,
            replay_shape: None,
            replay_room_ticks: Vec::new(),
            replay_room_burn_in_ticks: Vec::new(),
            vnext_context: None,
            accumulated_gradients,
            accumulation: None,
            replay_speech_active: false,
        })
    }

    pub const fn phenotype(&self) -> &BrainPhenotype {
        &self.phenotype
    }
    pub const fn source_foundation(&self) -> &FoundationWeightAsset {
        &self.source_foundation
    }
    pub const fn optimizer_step(&self) -> u32 {
        self.optimizer_step
    }
    pub fn hardware_receipt(&self) -> &GpuHardwareReceipt {
        self.session.backend().hardware_receipt()
    }
    pub fn session(&self) -> &GpuAuthoritativeSession {
        &self.session
    }
    pub fn vnext_context(&self) -> Option<&VNextReplayContext> {
        self.vnext_context.as_ref()
    }
    pub fn replay_output_buffer(&self) -> &wgpu::Buffer {
        &self.gpu.outputs
    }
    pub fn replay_state_buffer(&self) -> &wgpu::Buffer {
        &self.gpu.state
    }
    pub fn cancel_gradient_accumulation(&mut self) {
        self.accumulation = None;
    }

    fn require_replay_ready(&self) -> Result<(), TrainingError> {
        if !self.gpu.layout.replay || self.replay_shape.is_none() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        Ok(())
    }

    fn next_optimizer_step(&self) -> Result<u32, TrainingError> {
        self.optimizer_step.checked_add(1).ok_or_else(|| ScaffoldContractError::PhenotypeCompile.into())
    }

    /// Pick a replay width that fits the device's storage bindings.
    pub fn replay_batch_size(&self, sequences: &[&TrainingSequence], limit: usize) -> Result<usize, TrainingError> {
        let max_ticks =
            sequences.iter().map(|s| s.ticks.len()).max().ok_or(ScaffoldContractError::InvalidDecisionEvidence)?;
        let shared = sequences.iter().all(|s| sequence_has_constant_weight_deltas(s));
        let (device, _) = self.session.backend().offline_training_device_queue()?;
        let limits = device.limits();
        let max_binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let ctx = self.vnext_context.as_ref().filter(|c| c.has_active_features());
        let limit = limit.min(sequences.len()).clamp(1, 8);
        Ok((1..=limit)
            .rev()
            .find(|&w| {
                estimate_replay_batch_bytes(&self.phenotype, w, max_ticks, shared, ctx)
                    .is_ok_and(|(binding, total)| binding <= max_binding && total <= 512 * 1024 * 1024)
            })
            .unwrap_or(1))
    }

    pub fn set_vnext_context(&mut self, context: Option<VNextReplayContext>) -> Result<(), TrainingError> {
        if self.accumulation.is_some() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        if let Some(ctx) = &context {
            ctx.validate_for(&self.phenotype)?;
        }
        self.vnext_context = context;
        Ok(())
    }

    pub fn read_final_kv_scratchpad(&self) -> Result<Vec<f32>, TrainingError> {
        self.require_replay_ready()?;
        if !self.gpu.layout.kv_enabled() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let offset = u64::from(self.gpu.layout.kv_state) + u64::from(self.gpu.layout.ticks) * VNEXT_KV_LEN as u64;
        self.read_float_buffer(&self.gpu.state, offset * 4, VNEXT_KV_LEN)
    }

    pub fn replay_allocation_bytes(
        phenotype: &BrainPhenotype,
        sequence: &TrainingSequence,
    ) -> Result<u64, TrainingError> {
        sequence.validate_for(phenotype)?;
        let bytes = |meta_words: usize, l: PackedLayout| {
            let words = l.state_words
                + l.gradient_words
                + l.output_words
                + l.training_words
                + meta_words as u64
                + phenotype.synapses().len() as u64 * 5;
            words * 4 + u64::from(phenotype.microstep_count()) * u64::from(l.ticks) * HEADER_BYTES + READBACK_BYTES
        };
        let (m, r) = pack_metadata_and_layout(phenotype, Some(sequence))?;
        let (im, il) = pack_metadata_and_layout(phenotype, None)?;
        Ok(bytes(m.len(), r).max(bytes(im.len(), il)))
    }

    pub fn replay_storage_binding_bytes(
        phenotype: &BrainPhenotype,
        sequence: &TrainingSequence,
    ) -> Result<u64, TrainingError> {
        sequence.validate_for(phenotype)?;
        let (meta, l) = pack_metadata_and_layout(phenotype, Some(sequence))?;
        Ok([
            l.state_words,
            l.gradient_words,
            l.output_words,
            l.training_words,
            meta.len() as u64,
            phenotype.synapses().len() as u64 * 3,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
            * 4)
    }

    pub fn rebind_for_next_cohort(
        &mut self,
        next_phenotype: BrainPhenotype,
        next_asset: FoundationWeightAsset,
    ) -> Result<(), TrainingError> {
        if self.accumulation.is_some() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        next_phenotype.validate_against(&BrainCapacityClass::n2048())?;
        next_asset.validate_against(&next_phenotype)?;
        self.stage_mask.validate_for(&next_phenotype)?;
        validate_rebind_phenotype_compatibility(&self.phenotype, &next_phenotype, &next_asset)?;
        let weights = self.read_weights()?;
        if weights
            .iter()
            .zip(next_asset.weights())
            .zip(next_phenotype.synapses())
            .any(|((a, b), c)| a.to_bits() != b.to_bits() || a.to_bits() != c.genetic_weight().to_bits())
        {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        self.phenotype = next_phenotype;
        self.source_foundation = next_asset;
        self.replay_shape = None;
        self.replay_room_ticks.clear();
        self.replay_room_burn_in_ticks.clear();
        Ok(())
    }

    pub fn prepare_replay(&mut self, sequence: &TrainingSequence) -> Result<(), TrainingError> {
        self.prepare_replay_batch_with_vnext_kvs(&[sequence], None)
    }

    pub(crate) fn prepare_replay_batch_with_vnext_kvs(
        &mut self,
        sequences: &[&TrainingSequence],
        initial_kvs: Option<&[&[f32]]>,
    ) -> Result<(), TrainingError> {
        if sequences.is_empty() || sequences.len() > 64 {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        if let Some(kvs) = initial_kvs {
            if kvs.len() != sequences.len() {
                return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
            }
            if kvs.iter().any(|kv| !kv.is_empty() && (kv.len() != VNEXT_KV_LEN || kv.iter().any(|v| !v.is_finite()))) {
                return Err(ScaffoldContractError::InvalidSparseProjectionSchema.into());
            }
        }
        let first = sequences[0];
        for seq in sequences {
            if seq.ticks.iter().flat_map(|t| &t.candidates).any(|c| c.memory_readout.is_some()) {
                return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
            }
            seq.validate_for_vnext(&self.phenotype, self.vnext_context.as_ref())?;
            if !dendrites_equal(&first.initial.dendrites, &seq.initial.dendrites)
                || first.memory_candidate_gain.to_bits() != seq.memory_candidate_gain.to_bits()
            {
                return Err(ScaffoldContractError::PhenotypeCompile.into());
            }
        }
        self.replay_speech_active = false;
        let active_vnext = self.vnext_context.as_ref().filter(|c| c.has_active_features()).cloned();
        let max_ticks = sequences.iter().map(|s| s.ticks.len()).max().unwrap_or(0);
        let shared = sequences.iter().all(|s| sequence_has_constant_weight_deltas(s));
        let shape = (max_ticks, first.initial.dendrites.clone(), active_vnext.clone());
        let room_ticks: Vec<u32> = sequences.iter().map(|s| s.ticks.len() as u32).collect();
        let room_burn_in: Vec<u32> = sequences.iter().map(|s| s.burn_in_ticks as u32).collect();
        let next_step = self.next_optimizer_step()?;

        let can_reuse = self.gpu.layout.replay
            && self
                .replay_shape
                .as_ref()
                .is_some_and(|p| dendrites_equal(&p.1, &shape.1) && vnext_contexts_shape_equal(&p.2, &shape.2));
        if can_reuse {
            let (_, next_layout) = pack_metadata_and_layout_batch_with_vnext(
                &self.phenotype,
                Some(sequences),
                active_vnext.as_ref(),
                shared,
            )?;
            let total_steps = u64::from(next_layout.ticks) * u64::from(next_layout.microsteps);
            if self.gpu.state.size() >= next_layout.state_words * 4
                && self.gpu.gradients.size() >= next_layout.gradient_words * 4
                && self.gpu.outputs.size() >= next_layout.output_words * 4
                && self.gpu.training.size() >= next_layout.training_words * 4
                && self.gpu.step_headers.size() >= total_steps * HEADER_BYTES
            {
                self.gpu.layout = next_layout;
                let words = pack_replay_batch_with_vnext(
                    sequences,
                    self.gpu.layout,
                    self.phenotype.neuron_count(),
                    active_vnext.as_ref(),
                    initial_kvs,
                );
                let headers = build_step_headers_with_vnext(
                    &self.phenotype,
                    self.gpu.layout,
                    self.config,
                    next_step,
                    active_vnext.as_ref(),
                )?;
                let (_, queue) = self.session.backend().offline_training_device_queue()?;
                queue.write_buffer(&self.gpu.training, 0, bytemuck::cast_slice(&words));
                queue.write_buffer(&self.gpu.step_headers, 0, bytemuck::cast_slice(&headers));
                self.replay_shape = Some(shape);
                self.replay_room_ticks = room_ticks;
                self.replay_room_burn_in_ticks = room_burn_in;
                return Ok(());
            }
        }

        let (device, queue) = self.session.backend().offline_training_device_queue()?;
        let n_syn = self.phenotype.synapses().len();
        let zeros = vec![0.0; n_syn];
        let next = TrainerGpuState::new_for_replay_batch_with_vnext(
            device,
            &self.phenotype,
            &zeros,
            &self.stage_mask,
            Some(sequences),
            Some(&self.gpu.pipelines),
            active_vnext.as_ref(),
            shared,
        )?;
        let words = pack_replay_batch_with_vnext(
            sequences,
            next.layout,
            self.phenotype.neuron_count(),
            active_vnext.as_ref(),
            initial_kvs,
        );
        let headers =
            build_step_headers_with_vnext(&self.phenotype, next.layout, self.config, next_step, active_vnext.as_ref())?;
        queue.write_buffer(&next.training, 0, bytemuck::cast_slice(&words));
        queue.write_buffer(&next.step_headers, 0, bytemuck::cast_slice(&headers));
        let mut enc =
            device.create_command_encoder(&CommandEncoderDescriptor { label: Some("foundation-replay-reallocate") });
        enc.copy_buffer_to_buffer(&self.gpu.weights, 0, &next.weights, 0, n_syn as u64 * 4);
        enc.copy_buffer_to_buffer(&self.gpu._optimizer, 0, &next._optimizer, 0, n_syn as u64 * 12);
        queue.submit(Some(enc.finish()));
        self.gpu = next;
        self.replay_shape = Some(shape);
        self.replay_room_ticks = room_ticks;
        self.replay_room_burn_in_ticks = room_burn_in;
        Ok(())
    }

    pub fn upload_replay_speech_targets(
        &mut self,
        targets: &[Option<ReplaySpeechTarget>],
    ) -> Result<(), TrainingError> {
        if !self.gpu.layout.replay || self.gpu.layout.batch_size != 1 || targets.len() != self.gpu.layout.ticks as usize
        {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        let burn_in = (self.gpu.layout.burn_in_steps / self.gpu.layout.microsteps) as usize;
        let mut words = vec![0_u32; targets.len() * 384];
        let scales = crate::replay_speech_loss_scales(targets);
        for (tick, target) in targets.iter().enumerate() {
            if let Some(target) = target {
                target.validate()?;
                if tick < burn_in {
                    return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
                }
                let scale = scales[usize::from(target.token.is_none())];
                for step in 0..target.len() {
                    for (out, val) in target.step_logits(step).into_iter().enumerate() {
                        let idx = tick * 384 + step * 64 + out * 2;
                        words[idx] = val.to_bits();
                        words[idx + 1] = (target.output_weight(out) * scale).to_bits();
                    }
                }
            }
        }
        let (_, queue) = self.session.backend().offline_training_device_queue()?;
        queue.write_buffer(
            &self.gpu.training,
            u64::from(self.gpu.layout.replay_speech_targets) * 4,
            bytemuck::cast_slice(&words),
        );
        self.replay_speech_active = targets.iter().any(Option::is_some);
        Ok(())
    }

    pub fn replay_buffer_word_lengths(&self) -> Result<(u64, u64), TrainingError> {
        self.require_replay_ready()?;
        Ok((self.gpu.layout.output_words, self.gpu.layout.state_words))
    }

    pub fn read_replay_logits(&self) -> Result<Vec<f32>, TrainingError> {
        self.require_replay_ready()?;
        self.read_float_buffer(
            &self.gpu.outputs,
            u64::from(self.gpu.layout.candidate_logits) * 4,
            (self.gpu.layout.ticks * self.gpu.layout.candidate_capacity) as usize,
        )
    }

    pub(crate) fn read_replay_speech_diagnostics(
        &self,
        targets: &[Option<ReplaySpeechTarget>],
    ) -> Result<ReplaySpeechPayloadDiagnostics, TrainingError> {
        if !self.gpu.layout.replay || targets.len() != self.gpu.layout.ticks as usize {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        if !self.replay_speech_active {
            return Ok(ReplaySpeechPayloadDiagnostics::default());
        }
        let logits = self.read_float_buffer(
            &self.gpu.outputs,
            u64::from(self.gpu.layout.speech_logits) * 4,
            targets.len() * 192,
        )?;
        crate::replay_speech_payload_diagnostics(&logits, targets)
    }

    pub fn evaluate_replay(&mut self, sequence: &TrainingSequence) -> Result<TrainingReplayEvaluation, TrainingError> {
        self.prepare_replay(sequence)?;
        let ticks = sequence.ticks.len();
        let neurons = self.phenotype.neuron_count() as usize;
        let cands = self.gpu.layout.candidate_capacity as usize;
        let logits_n = ticks * cands;
        let state_n = ticks * neurons;
        let total = logits_n + state_n * 3;
        let (device, queue) = self.session.backend().offline_training_device_queue()?;
        let compact = gpu_util::zero_buffer(
            device,
            "replay-numerical-receipt",
            total as u64 * 4,
            BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        let mut enc =
            device.create_command_encoder(&CommandEncoderDescriptor { label: Some("replay-numerical-evaluation") });
        self.encode_replay_forward(&mut enc)?;
        enc.copy_buffer_to_buffer(
            &self.gpu.outputs,
            u64::from(self.gpu.layout.candidate_logits) * 4,
            &compact,
            0,
            logits_n as u64 * 4,
        );
        for (comp, base) in [self.gpu.layout.activations, self.gpu.layout.activity_ema, self.gpu.layout.metabolic]
            .into_iter()
            .enumerate()
        {
            for tick in 0..ticks {
                let src = base as usize + (tick + 1) * self.gpu.layout.microsteps as usize * neurons;
                let dst = logits_n + comp * state_n + tick * neurons;
                enc.copy_buffer_to_buffer(
                    &self.gpu.state,
                    src as u64 * 4,
                    &compact,
                    dst as u64 * 4,
                    neurons as u64 * 4,
                );
            }
        }
        queue.submit(Some(enc.finish()));
        let values = self.read_float_buffer(&compact, 0, total)?;
        let split = |idx: usize| -> Vec<Vec<f32>> {
            values[logits_n + idx * state_n..logits_n + (idx + 1) * state_n]
                .chunks_exact(neurons)
                .map(<[f32]>::to_vec)
                .collect()
        };
        Ok(TrainingReplayEvaluation {
            candidate_logits: sequence
                .ticks
                .iter()
                .enumerate()
                .map(|(t, r)| values[t * cands..t * cands + r.candidates.len()].to_vec())
                .collect(),
            final_activations: split(0),
            final_activity_ema: split(1),
            final_metabolic_load: split(2),
        })
    }

    fn collect_replay_rows(&self, include_burn_in: bool) -> Result<Vec<PpoReplayRow>, TrainingError> {
        self.require_replay_ready()?;
        let (steps, neurons, l) = (self.gpu.layout.microsteps, self.phenotype.neuron_count(), self.gpu.layout);
        let cap = if include_burn_in {
            self.replay_room_ticks.iter().map(|&t| t as usize).sum()
        } else {
            l.total_active_rows as usize
        };
        let mut rows = Vec::with_capacity(cap);
        for (b, (&ticks_b, &burn_b)) in self.replay_room_ticks.iter().zip(&self.replay_room_burn_in_ticks).enumerate() {
            let (b, start) = (b as u32, if include_burn_in { 0 } else { burn_b });
            let (o_off, s_off) = (b * l.output_room_stride, b * l.state_room_stride);
            for tick in start..ticks_b {
                rows.push(PpoReplayRow {
                    logits_word_offset: o_off + l.candidate_logits + tick * l.candidate_capacity,
                    features_word_offset: s_off + l.activations + (tick + 1) * steps * neurons,
                });
            }
        }
        Ok(rows)
    }

    pub fn replay_rows(&self) -> Result<Vec<PpoReplayRow>, TrainingError> {
        self.collect_replay_rows(false)
    }

    pub fn replay_all_rows(&self) -> Result<Vec<PpoReplayRow>, TrainingError> {
        self.collect_replay_rows(true)
    }

    pub fn encode_replay_forward(&self, encoder: &mut CommandEncoder) -> Result<(), TrainingError> {
        self.require_replay_ready()?;
        let l = self.gpu.layout;
        let batch = l.batch_size.max(1);
        let groups = self.phenotype.neuron_count().div_ceil(WORKGROUP_SIZE);
        encoder.clear_buffer(&self.gpu.state, 0, Some(l.state_words * 4));
        encoder.clear_buffer(&self.gpu.outputs, 0, Some(l.output_words * 4));
        gpu_util::dispatch_compute(
            encoder,
            &self.gpu.pipelines.initialize,
            &self.gpu.bind_group,
            &[0],
            [groups, batch, 1],
            "replay-initial-state",
        );
        self.gpu.record_forward(encoder, l.ticks * l.microsteps, groups);
        gpu_util::dispatch_compute(
            encoder,
            &self.gpu.pipelines.candidate_forward,
            &self.gpu.bind_group,
            &[0],
            [1, l.ticks, batch],
            "replay-all-candidate-logits",
        );
        if l.vnext_flags & VNextNeuralConfig::FLAG_CONSEQUENCE_ROLLOUT != 0 {
            gpu_util::dispatch_compute(
                encoder,
                &self.gpu.pipelines.consequence_forward,
                &self.gpu.bind_group,
                &[0],
                [l.ticks, batch, 1],
                "replay-consequence-rollout",
            );
        }
        Ok(())
    }

    fn encode_replay_gradients(
        &self,
        encoder: &mut CommandEncoder,
        adjoints: &wgpu::Buffer,
        adjoint_offset: u64,
    ) -> Result<(), TrainingError> {
        let l = self.gpu.layout;
        let batch = l.batch_size.max(1);
        let count = l.total_active_rows * l.candidate_capacity;
        if !adjoint_offset.is_multiple_of(4)
            || adjoint_offset.checked_add(u64::from(count) * 4).is_none_or(|end| end > adjoints.size())
        {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        encoder.clear_buffer(&self.gpu.gradients, 0, Some(l.gradient_words * 4));
        encoder.copy_buffer_to_buffer(
            adjoints,
            adjoint_offset,
            &self.gpu.gradients,
            u64::from(l.adjoints) * 4,
            u64::from(count) * 4,
        );
        let groups = self.phenotype.neuron_count().div_ceil(WORKGROUP_SIZE);
        let wgroups = (self.phenotype.synapses().len() as u32).div_ceil(WORKGROUP_SIZE);
        let bg = &self.gpu.bind_group;
        let p = &self.gpu.pipelines;
        gpu_util::dispatch_compute(
            encoder,
            &p.seed_candidate,
            bg,
            &[0],
            [groups, l.ticks, batch],
            "replay-seed-policy-adjoints",
        );
        if self.replay_speech_active {
            gpu_util::dispatch_compute(
                encoder,
                &p.speech_forward,
                bg,
                &[0],
                [l.ticks, 1, batch],
                "replay-speech-forward",
            );
            gpu_util::dispatch_compute(
                encoder,
                &p.seed_speech,
                bg,
                &[0],
                [1, l.ticks, batch],
                "replay-speech-adjoints",
            );
        }
        self.gpu.record_backward(encoder, l.ticks * l.microsteps, groups);
        gpu_util::dispatch_compute(
            encoder,
            &p.recurrent_gradients,
            bg,
            &[0],
            [wgroups, 1, 1],
            "replay-recurrent-gradients",
        );
        gpu_util::dispatch_compute(
            encoder,
            &p.candidate_gradients,
            bg,
            &[0],
            [wgroups, 1, 1],
            "replay-decoder-gradients",
        );
        if self.replay_speech_active {
            gpu_util::dispatch_compute(
                encoder,
                &p.speech_gradients,
                bg,
                &[0],
                [wgroups, 1, 1],
                "replay-speech-gradients",
            );
        }
        gpu_util::dispatch_compute(encoder, &p.gradient_norm, bg, &[0], [1, 1, 1], "replay-gradient-norm");
        Ok(())
    }

    fn write_header0(&self, layout: PackedLayout, optimizer_step: u32) -> Result<(), TrainingError> {
        let active_vnext = self.vnext_context.as_ref().filter(|c| c.has_active_features());
        let header0 =
            build_single_step_header_with_vnext(&self.phenotype, layout, self.config, optimizer_step, active_vnext, 0)?;
        let (_, queue) = self.session.backend().offline_training_device_queue()?;
        queue.write_buffer(&self.gpu.step_headers, 0, bytemuck::cast_slice(&header0));
        Ok(())
    }

    fn submit_and_read_2_f32(&self, mut encoder: CommandEncoder, src_bytes: u64) -> Result<[f32; 2], TrainingError> {
        encoder.copy_buffer_to_buffer(&self.gpu.outputs, src_bytes, &self.gpu.readback, 0, 8);
        let (device, queue) = self.session.backend().offline_training_device_queue()?;
        gpu_util::submit_and_map_read(device, queue, encoder, &self.gpu.readback, 8, |mapped| {
            let s = bytemuck::cast_slice::<u8, f32>(mapped);
            if !s[0].is_finite() || !s[1].is_finite() {
                return Err(TrainingError::MalformedReadback);
            }
            Ok([s[0], s[1]])
        })
    }

    pub fn probe_replay_gradients(
        &mut self,
        sequence: &TrainingSequence,
        adjoints: &[Vec<f32>],
    ) -> Result<TrainingGradientProbe, TrainingError> {
        self.probe_replay_gradients_with_speech(sequence, adjoints, &vec![None; sequence.ticks.len()])
    }

    pub fn probe_replay_gradients_with_speech(
        &mut self,
        sequence: &TrainingSequence,
        adjoints: &[Vec<f32>],
        speech: &[Option<ReplaySpeechTarget>],
    ) -> Result<TrainingGradientProbe, TrainingError> {
        sequence.validate_for_vnext(&self.phenotype, self.vnext_context.as_ref())?;
        if adjoints.len() != sequence.ticks.len() - sequence.burn_in_ticks
            || adjoints
                .iter()
                .zip(&sequence.ticks[sequence.burn_in_ticks..])
                .any(|(a, t)| a.len() != t.candidates.len() || a.iter().any(|v| !v.is_finite()))
        {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        self.prepare_replay(sequence)?;
        self.upload_replay_speech_targets(speech)?;
        let mut packed = vec![0.0_f32; adjoints.len() * MAX_ACTION_CANDIDATES];
        for (row, vals) in adjoints.iter().enumerate() {
            packed[row * MAX_ACTION_CANDIDATES..row * MAX_ACTION_CANDIDATES + vals.len()].copy_from_slice(vals);
        }
        let (device, queue) = self.session.backend().offline_training_device_queue()?;
        let adj_buf = gpu_util::buffer_init(device, "gradient-probe-adjoints", &packed, BufferUsages::COPY_SRC);
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor { label: Some("replay-gradient-probe") });
        self.encode_replay_forward(&mut enc)?;
        self.encode_replay_gradients(&mut enc, &adj_buf, 0)?;
        queue.submit(Some(enc.finish()));
        let logits = self.read_replay_logits()?;
        let mut objective = 0.0_f64;
        for (row, vals) in adjoints.iter().enumerate() {
            for (c, adj) in vals.iter().enumerate() {
                objective +=
                    f64::from(*adj) * f64::from(logits[(row + sequence.burn_in_ticks) * MAX_ACTION_CANDIDATES + c]);
            }
        }
        if self.replay_speech_active {
            let sp = self.read_float_buffer(
                &self.gpu.outputs,
                u64::from(self.gpu.layout.speech_logits) * 4,
                sequence.ticks.len() * 192,
            )?;
            let scales = crate::replay_speech_loss_scales(speech);
            for (tick, label) in speech.iter().enumerate() {
                if let Some(label) = label {
                    let scale = scales[usize::from(label.token.is_none())];
                    for step in 0..label.len() {
                        for (out, target) in label.step_logits(step).iter().enumerate() {
                            let err = f64::from(sp[(tick * 6 + step) * 32 + out] - target);
                            objective += f64::from(label.output_weight(out) * scale) * err * err;
                        }
                    }
                }
            }
        }
        let gradients = self.read_float_buffer(
            &self.gpu.gradients,
            u64::from(self.gpu.layout.weight_gradients) * 4,
            self.phenotype.synapses().len(),
        )?;
        if !objective.is_finite() {
            return Err(TrainingError::MalformedReadback);
        }
        Ok(TrainingGradientProbe { objective, gradients })
    }

    pub fn submit_replay_update(
        &mut self,
        mut encoder: CommandEncoder,
        adjoints: &wgpu::Buffer,
        adjoint_offset: u64,
    ) -> Result<u32, TrainingError> {
        self.require_replay_ready()?;
        if self.accumulation.is_some() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let next = self.next_optimizer_step()?;
        self.write_header0(self.gpu.layout, next)?;
        self.encode_replay_gradients(&mut encoder, adjoints, adjoint_offset)?;
        let wgroups = (self.phenotype.synapses().len() as u32).div_ceil(WORKGROUP_SIZE);
        gpu_util::dispatch_compute(
            &mut encoder,
            &self.gpu.pipelines.validate_adamw,
            &self.gpu.bind_group,
            &[0],
            [1, 1, 1],
            "validate-adamw-update",
        );
        gpu_util::dispatch_compute(
            &mut encoder,
            &self.gpu.pipelines.adamw,
            &self.gpu.bind_group,
            &[0],
            [wgroups, 1, 1],
            "replay-adamw",
        );
        let r = self.submit_and_read_2_f32(encoder, u64::from(self.gpu.layout.metrics + 2) * 4)?;
        if r[0] < 0.0 || r[1] != 1.0 {
            return Err(TrainingError::MalformedReadback);
        }
        self.optimizer_step = next;
        Ok(next)
    }

    pub fn begin_gradient_accumulation(&mut self, expected_sequences: u32) -> Result<(), TrainingError> {
        if expected_sequences == 0 || self.accumulation.is_some() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let (device, queue) = self.session.backend().offline_training_device_queue()?;
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor { label: Some("begin-gradient-batch") });
        enc.clear_buffer(&self.accumulated_gradients, 0, None);
        queue.submit(Some(enc.finish()));
        self.accumulation = Some((expected_sequences, 0));
        Ok(())
    }

    pub fn accumulate_replay_gradients(
        &mut self,
        mut encoder: CommandEncoder,
        adjoints: &wgpu::Buffer,
        adjoint_offset: u64,
        scale: f32,
    ) -> Result<u32, TrainingError> {
        let (expected, count) = self.accumulation.ok_or(ScaffoldContractError::PhenotypeCompile)?;
        if !self.gpu.layout.replay
            || self.replay_shape.is_none()
            || count >= expected
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        self.encode_replay_gradients(&mut encoder, adjoints, adjoint_offset)?;
        let mut layout = self.gpu.layout;
        layout.gradient_scale = scale;
        let next = self.next_optimizer_step()?;
        self.write_header0(layout, next)?;
        let bytes = self.phenotype.synapses().len() as u64 * 4;
        let acc_off = u64::from(layout.accumulated_weights) * 4;
        encoder.copy_buffer_to_buffer(&self.accumulated_gradients, 0, &self.gpu.gradients, acc_off, bytes);
        gpu_util::dispatch_compute(
            &mut encoder,
            &self.gpu.pipelines.validate_accumulation,
            &self.gpu.bind_group,
            &[0],
            [1, 1, 1],
            "validate-gradient-accumulation",
        );
        let wgroups = (self.phenotype.synapses().len() as u32).div_ceil(WORKGROUP_SIZE);
        gpu_util::dispatch_compute(
            &mut encoder,
            &self.gpu.pipelines.accumulate,
            &self.gpu.bind_group,
            &[0],
            [wgroups, 1, 1],
            "accumulate-sequence-gradient",
        );
        encoder.copy_buffer_to_buffer(&self.gpu.gradients, acc_off, &self.accumulated_gradients, 0, bytes);
        let r = self.submit_and_read_2_f32(encoder, u64::from(self.gpu.layout.metrics + 2) * 4)?;
        if !r[0].is_finite() || r[0] < 0.0 || r[1] != 1.0 {
            return Err(TrainingError::MalformedReadback);
        }
        self.accumulation = Some((expected, count + 1));
        Ok(count + 1)
    }

    pub fn apply_accumulated_gradients(&mut self, mut encoder: CommandEncoder) -> Result<u32, TrainingError> {
        let (expected, count) = self.accumulation.ok_or(ScaffoldContractError::PhenotypeCompile)?;
        if count != expected || !self.gpu.layout.replay || self.replay_shape.is_none() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let next = self.next_optimizer_step()?;
        self.write_header0(self.gpu.layout, next)?;
        encoder.copy_buffer_to_buffer(
            &self.accumulated_gradients,
            0,
            &self.gpu.gradients,
            u64::from(self.gpu.layout.weight_gradients) * 4,
            self.phenotype.synapses().len() as u64 * 4,
        );
        let wgroups = (self.phenotype.synapses().len() as u32).div_ceil(WORKGROUP_SIZE);
        let bg = &self.gpu.bind_group;
        let p = &self.gpu.pipelines;
        gpu_util::dispatch_compute(&mut encoder, &p.gradient_norm, bg, &[0], [1, 1, 1], "batch-gradient-norm");
        gpu_util::dispatch_compute(&mut encoder, &p.validate_adamw, bg, &[0], [1, 1, 1], "validate-batch-adamw");
        gpu_util::dispatch_compute(&mut encoder, &p.adamw, bg, &[0], [wgroups, 1, 1], "batch-adamw");
        let r = self.submit_and_read_2_f32(encoder, u64::from(self.gpu.layout.metrics + 2) * 4)?;
        if r[0] < 0.0 || r[1] != 1.0 {
            return Err(TrainingError::MalformedReadback);
        }
        self.optimizer_step = next;
        self.accumulation = None;
        Ok(next)
    }

    pub fn set_stage_mask(&mut self, mask: StageTrainableMask) -> Result<(), TrainingError> {
        if self.accumulation.is_some() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        mask.validate_for(&self.phenotype)?;
        let (_, queue) = self.session.backend().offline_training_device_queue()?;
        queue.write_buffer(&self.gpu.mask, 0, bytemuck::cast_slice(mask.words()));
        self.stage_mask = mask;
        Ok(())
    }

    pub fn export_candidate(
        &self,
        training_stage: TrainingStageManifest,
    ) -> Result<FoundationWeightAsset, TrainingError> {
        Ok(FoundationWeightAsset::from_trained_weights(&self.phenotype, self.read_weights()?, training_stage)?)
    }

    pub fn read_weights(&self) -> Result<Vec<f32>, TrainingError> {
        self.read_float_buffer(&self.gpu.weights, 0, self.phenotype.synapses().len())
    }

    pub fn checkpoint(&self) -> Result<FoundationTrainerCheckpoint, TrainingError> {
        if self.accumulation.is_some() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let (device, queue) = self.session.backend().offline_training_device_queue()?;
        let layout = checkpoint_readback::CheckpointReadbackLayout::new(
            self.phenotype.synapses().len(),
            device.limits().max_buffer_size,
        )?;
        layout.validate_source_sizes(self.gpu.weights.size(), self.gpu._optimizer.size())?;
        let mut pool = self.gpu.staging.borrow_mut();
        let staging = pool.acquire(device, layout.total_bytes);
        let mut enc = device
            .create_command_encoder(&CommandEncoderDescriptor { label: Some("foundation-trainer-checkpoint-export") });
        enc.copy_buffer_to_buffer(&self.gpu.weights, 0, staging, 0, layout.lane_bytes);
        enc.copy_buffer_to_buffer(&self.gpu._optimizer, 0, staging, layout.lane_bytes, layout.optimizer_bytes);
        let state =
            gpu_util::submit_and_map_read(device, queue, enc, staging, layout.total_bytes, |m| layout.decode(m))?;
        Ok(FoundationTrainerCheckpoint {
            schema_version: 2,
            phenotype_hash: self.phenotype.phenotype_hash(),
            source_foundation_digest: self.source_foundation.digest(),
            optimizer_step: self.optimizer_step,
            config: self.config,
            stage_mask: self.stage_mask.clone(),
            weights: state.weights,
            first_moment: state.first_moment,
            second_moment: state.second_moment,
            update_ages: state.update_ages,
        })
    }

    pub fn set_step_hyperparameters(
        &mut self,
        learning_rate: Option<f32>,
        weight_decay: Option<f32>,
    ) -> Result<(), TrainingError> {
        if self.accumulation.is_some() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let mut config = self.config;
        config.learning_rate = learning_rate.unwrap_or(config.learning_rate);
        config.weight_decay = weight_decay.unwrap_or(config.weight_decay);
        config.validate()?;
        self.config = config;
        Ok(())
    }

    pub fn restore_checkpoint(&mut self, checkpoint: &FoundationTrainerCheckpoint) -> Result<(), TrainingError> {
        if self.accumulation.is_some() {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        checkpoint.validate_for(&self.phenotype, self.source_foundation.digest())?;
        let n = self.phenotype.synapses().len() as u64;
        let (_, queue) = self.session.backend().offline_training_device_queue()?;
        queue.write_buffer(&self.gpu.weights, 0, bytemuck::cast_slice(&checkpoint.weights));
        queue.write_buffer(&self.gpu._optimizer, 0, bytemuck::cast_slice(&checkpoint.first_moment));
        queue.write_buffer(&self.gpu._optimizer, n * 4, bytemuck::cast_slice(&checkpoint.second_moment));
        queue.write_buffer(&self.gpu._optimizer, n * 8, bytemuck::cast_slice(&checkpoint.update_ages));
        queue.write_buffer(&self.gpu.mask, 0, bytemuck::cast_slice(checkpoint.stage_mask.words()));
        self.config = checkpoint.config;
        self.stage_mask = checkpoint.stage_mask.clone();
        self.optimizer_step = checkpoint.optimizer_step;
        Ok(())
    }

    fn read_float_buffer(&self, buffer: &wgpu::Buffer, offset: u64, count: usize) -> Result<Vec<f32>, TrainingError> {
        self.gpu.staging.borrow_mut().read_finite_f32(&self.session, buffer, offset, count)
    }
}

impl TrainerGpuState {
    fn record_forward(&self, encoder: &mut CommandEncoder, total_steps: u32, neuron_groups: u32) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("foundation-trainer-forward-microsteps"),
            timestamp_writes: None,
        });
        let (kv_enabled, steps_per_tick, batch) =
            (self.layout.kv_enabled(), self.layout.microsteps.max(1), self.layout.batch_size.max(1));
        let kv_groups = (VNEXT_KV_LEN as u32).div_ceil(WORKGROUP_SIZE);
        for step in 0..total_steps {
            let off = step * HEADER_BYTES as u32;
            pass.set_pipeline(&self.pipelines.forward);
            pass.set_bind_group(0, &self.bind_group, &[off]);
            pass.dispatch_workgroups(neuron_groups.max(1), batch, 1);
            if kv_enabled && (step % steps_per_tick) + 1 == steps_per_tick {
                pass.set_pipeline(&self.pipelines.forward_kv);
                pass.set_bind_group(0, &self.bind_group, &[off]);
                pass.dispatch_workgroups(kv_groups, batch, 1);
            }
        }
    }

    fn record_backward(&self, encoder: &mut CommandEncoder, total_steps: u32, neuron_groups: u32) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("foundation-trainer-backward-microsteps"),
            timestamp_writes: None,
        });
        let (kv_enabled, steps_per_tick, batch) =
            (self.layout.kv_enabled(), self.layout.microsteps.max(1), self.layout.batch_size.max(1));
        let kv_groups = (VNEXT_KV_LEN as u32).div_ceil(WORKGROUP_SIZE);
        for step in (self.layout.burn_in_steps..total_steps).rev() {
            let (local_step, tick) = (step % steps_per_tick, step / steps_per_tick);
            pass.set_bind_group(0, &self.bind_group, &[step * HEADER_BYTES as u32]);
            if kv_enabled && local_step + 1 == steps_per_tick && tick + 1 < self.layout.ticks {
                pass.set_pipeline(&self.pipelines.backward_kv_tick);
                pass.dispatch_workgroups(1, batch, 1);
            }
            pass.set_pipeline(&self.pipelines.backward_local);
            pass.dispatch_workgroups(neuron_groups.max(1), batch, 1);
            pass.set_pipeline(&self.pipelines.backward_sources);
            pass.dispatch_workgroups(neuron_groups.max(1), batch, 1);
            if kv_enabled {
                pass.set_pipeline(&self.pipelines.backward_kv_reads);
                pass.dispatch_workgroups(kv_groups, batch, 1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new_for_replay_batch_with_vnext(
        device: &wgpu::Device,
        phenotype: &BrainPhenotype,
        initial_weights: &[f32],
        mask: &StageTrainableMask,
        replay_batch: Option<&[&TrainingSequence]>,
        cached_pipelines: Option<&TrainerPipelines>,
        vnext: Option<&VNextReplayContext>,
        shared_weight_deltas: bool,
    ) -> Result<Self, TrainingError> {
        let (meta, layout) =
            pack_metadata_and_layout_batch_with_vnext(phenotype, replay_batch, vnext, shared_weight_deltas)?;
        let limits = device.limits();
        for words in
            [layout.state_words, layout.gradient_words, layout.output_words, layout.training_words, meta.len() as u64]
        {
            if words * 4 > limits.max_storage_buffer_binding_size || words * 4 > limits.max_buffer_size {
                return Err(ScaffoldContractError::PhenotypeCompile.into());
            }
        }
        let total_steps = layout.microsteps * layout.ticks;
        if !HEADER_BYTES.is_multiple_of(u64::from(limits.min_uniform_buffer_offset_alignment))
            || u64::from(total_steps.saturating_sub(1)) * HEADER_BYTES > u64::from(u32::MAX)
            || u64::from(total_steps) * HEADER_BYTES > limits.max_buffer_size
        {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let header_words = usize::try_from(total_steps)
            .ok()
            .and_then(|s| s.checked_mul(HEADER_WORDS))
            .ok_or(ScaffoldContractError::PhenotypeCompile)?;
        let rw = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        let step_headers = gpu_util::zero_buffer(
            device,
            "foundation-trainer-step-headers",
            header_words as u64 * 4,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let meta_buf = gpu_util::buffer_init(device, "foundation-trainer-meta", &meta, BufferUsages::STORAGE);
        let weights = gpu_util::buffer_init(device, "foundation-trainer-weights", initial_weights, rw);
        let optimizer =
            gpu_util::zero_buffer(device, "foundation-trainer-optimizer", initial_weights.len() as u64 * 12, rw);
        let training = gpu_util::zero_buffer(
            device,
            "foundation-trainer-sequence",
            layout.training_words * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let state = gpu_util::zero_buffer(device, "foundation-trainer-state", layout.state_words * 4, rw);
        let gradients = gpu_util::zero_buffer(device, "foundation-trainer-gradients", layout.gradient_words * 4, rw);
        let outputs = gpu_util::zero_buffer(device, "foundation-trainer-outputs", layout.output_words * 4, rw);
        let mask_buf = gpu_util::buffer_init(
            device,
            "foundation-trainer-stage-mask",
            mask.words(),
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        );
        let readback = gpu_util::staging_buffer(device, "foundation-trainer-step-readback", READBACK_BYTES);

        let bgl = cached_pipelines.map_or_else(
            || {
                let ro = wgpu::BufferBindingType::Storage { read_only: true };
                let st = wgpu::BufferBindingType::Storage { read_only: false };
                gpu_util::bind_group_layout(
                    device,
                    "foundation-trainer-bind-group-layout",
                    &[wgpu::BufferBindingType::Uniform, ro, st, st, ro, st, st, st, ro],
                    NonZeroU64::new(HEADER_BYTES),
                )
            },
            |p| p.bind_group_layout.clone(),
        );
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("foundation-trainer-bind-group"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &step_headers,
                        offset: 0,
                        size: NonZeroU64::new(HEADER_BYTES),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: meta_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: weights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: optimizer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: training.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: state.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: gradients.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: outputs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: mask_buf.as_entire_binding() },
            ],
        });
        let pipelines = cached_pipelines.cloned().unwrap_or_else(|| {
            let pl = gpu_util::pipeline_layout(device, "foundation-trainer-pipeline-layout", &bgl);
            let shader = gpu_util::shader_module(device, "foundation-trainer-wgsl", TRAINER_WGSL);
            let p = |ep| gpu_util::compute_pipeline(device, &pl, &shader, ep);
            TrainerPipelines {
                bind_group_layout: bgl,
                initialize: p("initialize_replay_state"),
                forward: p("forward_microstep"),
                forward_kv: p("forward_kv_tick_update"),
                candidate_forward: p("forward_candidate_logits"),
                consequence_forward: p("forward_consequence_rollout"),
                speech_forward: p("forward_speech_logits"),
                seed_candidate: p("seed_candidate_activation_gradients"),
                seed_speech: p("seed_speech_activation_gradients"),
                backward_local: p("backward_local"),
                backward_sources: p("backward_recurrent_sources"),
                backward_kv_reads: p("backward_kv_reads"),
                backward_kv_tick: p("backward_kv_tick_update"),
                recurrent_gradients: p("recurrent_weight_gradients"),
                candidate_gradients: p("candidate_weight_gradients"),
                speech_gradients: p("speech_weight_gradients"),
                gradient_norm: p("reduce_gradient_norm"),
                validate_adamw: p("validate_adamw"),
                validate_accumulation: p("validate_accumulation"),
                accumulate: p("accumulate_weight_gradients"),
                adamw: p("apply_adamw"),
            }
        });
        Ok(Self {
            step_headers,
            _meta: meta_buf,
            weights,
            _optimizer: optimizer,
            training,
            state,
            gradients,
            outputs,
            mask: mask_buf,
            readback,
            staging: RefCell::new(gpu_util::StagingPool::new("foundation-trainer-readback")),
            bind_group,
            pipelines,
            layout,
        })
    }
}

#[derive(Clone)]
struct CachedPhenotypeMetadata {
    prefix_meta: Vec<u32>,
    target_offsets: u32,
    incoming_ids: u32,
    source_offsets: u32,
    outgoing_ids: u32,
    synapse_records: u32,
    dynamics: u32,
    family_biases: u32,
    speech_offsets: u32,
    decoder_offset_counts: [u32; 9],
    decoder_ids_vec: Vec<u32>,
}

fn metadata_float_bits_digest(phenotype: &BrainPhenotype) -> [u64; 4] {
    let mut digest = alife_core::CanonicalDigestBuilder::new(b"alife.training.metadata-float-bits.v1");
    digest.write_sequence_len(phenotype.neuron_dynamics().len());
    for row in phenotype.neuron_dynamics() {
        for v in [row.bias(), row.leak(), row.homeostatic_gain(), row.metabolic_decay(), row.activity_ema_decay()] {
            digest.write_u32(v.to_bits());
        }
    }
    digest.write_sequence_len(phenotype.candidate_decoder().families().len());
    for f in phenotype.candidate_decoder().families() {
        digest.write_u32(f.bias().to_bits());
    }
    digest.finish256()
}

fn cached_phenotype_metadata(phenotype: &BrainPhenotype) -> Result<CachedPhenotypeMetadata, TrainingError> {
    type Key = (alife_core::PhenotypeHash, [u64; 4], [u64; 4]);
    static CACHE: OnceLock<Mutex<VecDeque<(Key, CachedPhenotypeMetadata)>>> = OnceLock::new();
    let key = (phenotype.phenotype_hash(), phenotype.compiler_inputs_digest(), metadata_float_bits_digest(phenotype));
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(8)));
    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let entry = guard.remove(pos).expect("checked cache index");
            let val = entry.1.clone();
            guard.push_back(entry);
            return Ok(val);
        }
    }
    let n = phenotype.neuron_count() as usize;
    // Keep canonical weight indices stable. Omit inactive edges in both
    // traversals and mark them as neither recurrent nor decoder so the
    // direct per-weight derivative kernel cannot write gradients for them.
    let expression = alife_core::phenotype::RecurrentExpression::for_brain(phenotype);
    let mut incoming: Vec<_> = phenotype
        .synapses()
        .iter()
        .enumerate()
        .filter(|(i, s)| matches!(s.kind(), CompiledSynapseKind::Recurrent) && !expression.withdrawn(*i))
        .map(|(i, s)| (s.target(), s.source(), i as u32))
        .collect();
    incoming.sort_unstable();
    let mut outgoing: Vec<_> = phenotype
        .synapses()
        .iter()
        .enumerate()
        .filter(|(i, _)| !expression.withdrawn(*i))
        .map(|(i, s)| (s.source(), s.target(), i as u32))
        .collect();
    outgoing.sort_unstable();
    let mut prefix_meta = Vec::new();
    let target_offsets = push_offsets(&mut prefix_meta, n, incoming.iter().map(|e| e.0))?;
    let incoming_ids = as_u32(prefix_meta.len())?;
    prefix_meta.extend(incoming.iter().map(|e| e.2));
    let source_offsets = push_offsets(&mut prefix_meta, n, outgoing.iter().map(|e| e.0))?;
    let outgoing_ids = as_u32(prefix_meta.len())?;
    prefix_meta.extend(outgoing.iter().map(|e| e.2));
    let synapse_records = as_u32(prefix_meta.len())?;
    for (id, s) in phenotype.synapses().iter().enumerate() {
        let proj =
            phenotype.projections().get(usize::from(s.route_index())).ok_or(ScaffoldContractError::PhenotypeCompile)?;
        let (kind, head, fam, lane) = match s.kind() {
            CompiledSynapseKind::Recurrent => (u32::from(!expression.withdrawn(id)), 0, 0, 0),
            CompiledSynapseKind::Decoder(c) => {
                (2, c.head().raw(), u32::from(c.family().raw()), u32::from(c.input_lane()))
            }
        };
        let sign = phenotype.genetic_weight_sign_policy(s.kind(), proj.projection_type()) as u32;
        prefix_meta.extend_from_slice(&[
            s.source(),
            s.target(),
            kind | (u32::from(s.route_index()) << 8),
            u32::from(proj.update_cadence().raw()),
            head,
            fam,
            lane,
            sign,
        ]);
    }
    let dynamics = as_u32(prefix_meta.len())?;
    for r in phenotype.neuron_dynamics() {
        prefix_meta.extend_from_slice(&[
            r.bias().to_bits(),
            r.leak().to_bits(),
            u32::from(r.activation().raw()),
            r.homeostatic_gain().to_bits(),
            r.metabolic_decay().to_bits(),
            r.activity_ema_decay().to_bits(),
            0,
            0,
        ]);
    }
    let family_biases = as_u32(prefix_meta.len())?;
    let mut biases = [0.0_f32; 8];
    for f in phenotype.candidate_decoder().families() {
        biases[usize::from(f.family().raw())] = f.bias();
    }
    prefix_meta.extend(biases.into_iter().map(f32::to_bits));
    let speech_offsets = as_u32(prefix_meta.len())?;
    let speech_start = phenotype.candidate_decoder().motor_start() + SpeechDecoderLayoutV1::MOTOR_TARGET_OFFSET;
    let mut speech_ids = Vec::new();
    for out in 0..32_u32 {
        prefix_meta.push(as_u32(speech_ids.len())?);
        speech_ids.extend(phenotype.synapses().iter().enumerate()
            .filter(|(_, s)| matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == alife_core::DecoderHeadKind::SpeechPayload) && s.target() == speech_start + out)
            .map(|(i, _)| i as u32));
    }
    prefix_meta.push(as_u32(speech_ids.len())?);
    prefix_meta.extend(speech_ids);
    let mut decoder_offset_counts = [0_u32; 9];
    let mut decoder_ids_vec = Vec::new();
    for fam in 0..8u8 {
        decoder_offset_counts[usize::from(fam)] = as_u32(decoder_ids_vec.len())?;
        decoder_ids_vec.extend(phenotype.synapses().iter().enumerate().filter_map(|(i, s)| match s.kind() {
            CompiledSynapseKind::Decoder(c) if c.family().raw() == fam && c.head().raw() != 3 => Some(i as u32),
            _ => None,
        }));
    }
    decoder_offset_counts[8] = as_u32(decoder_ids_vec.len())?;
    let value = CachedPhenotypeMetadata {
        prefix_meta,
        target_offsets,
        incoming_ids,
        source_offsets,
        outgoing_ids,
        synapse_records,
        dynamics,
        family_biases,
        speech_offsets,
        decoder_offset_counts,
        decoder_ids_vec,
    };
    if let Ok(mut guard) = cache.lock() {
        if !guard.iter().any(|(k, _)| *k == key) {
            if guard.len() >= 8 {
                guard.pop_front();
            }
            guard.push_back((key, value.clone()));
        }
    }
    Ok(value)
}

fn pack_metadata_and_layout(
    phenotype: &BrainPhenotype,
    replay: Option<&TrainingSequence>,
) -> Result<(Vec<u32>, PackedLayout), TrainingError> {
    let shared = replay.is_some_and(sequence_has_constant_weight_deltas);
    let seqs = replay.map(|s| [s]);
    pack_metadata_and_layout_batch_with_vnext(phenotype, seqs.as_ref().map(|a| a.as_slice()), None, shared)
}

fn pack_vnext_sparse_edges(
    meta: &mut Vec<u32>,
    neuron_count: usize,
    vnext: Option<&VNextReplayContext>,
) -> Result<(u32, u32, u32, u32), TrainingError> {
    let edges = vnext.map_or(&[][..], |ctx| ctx.sparse_edges.as_slice());
    if edges.is_empty() {
        return Ok((0, 0, 0, 0));
    }
    let mut inc: Vec<_> = edges.iter().map(|&(s, t, w)| (t, s, w.to_bits())).collect();
    inc.sort_unstable_by_key(|r| (r.0, r.1));
    let t_off = push_offsets(meta, neuron_count, inc.iter().map(|r| r.0))?;
    let inc_base = as_u32(meta.len())?;
    for (_, s, w) in inc {
        meta.extend_from_slice(&[s, w]);
    }
    let mut out: Vec<_> = edges.iter().map(|&(s, t, w)| (s, t, w.to_bits())).collect();
    out.sort_unstable_by_key(|r| (r.0, r.1));
    let s_off = push_offsets(meta, neuron_count, out.iter().map(|r| r.0))?;
    let out_base = as_u32(meta.len())?;
    for (_, t, w) in out {
        meta.extend_from_slice(&[t, w]);
    }
    Ok((t_off, inc_base, s_off, out_base))
}

fn compute_replay_buffer_layout(
    phenotype: &BrainPhenotype,
    batch_size: u64,
    ticks: u64,
    shared_weight_deltas: bool,
    vnext: Option<&VNextReplayContext>,
) -> Result<PackedLayout, TrainingError> {
    let err = || TrainingError::from(ScaffoldContractError::PhenotypeCompile);
    let (neurons, synapses) = (u64::from(phenotype.neuron_count()), phenotype.synapses().len() as u64);
    let route_count = as_u32(phenotype.projections().len())?;
    let microsteps =
        vnext.map_or(u64::from(phenotype.microstep_count()), |c| u64::from(c.effective_microsteps(phenotype)));
    let vnext_flags = vnext.map_or(0_u32, |c| c.flags_u32());
    let kv_enabled = (vnext_flags & VNextNeuralConfig::FLAG_KV_SCRATCHPAD) != 0;
    let kv_len = VNEXT_KV_LEN as u64;
    let kv_words = if kv_enabled { (ticks + 1) * kv_len } else { 0 };
    let cand_cap = MAX_ACTION_CANDIDATES as u64;
    let total_steps = ticks.checked_mul(microsteps).ok_or_else(err)?;
    let state_count = (total_steps + 1).checked_mul(neurons).ok_or_else(err)?;

    let state_room_stride = as_u32(state_count.checked_mul(3).and_then(|v| v.checked_add(kv_words)).ok_or_else(err)?)?;
    let state_words = batch_size.checked_mul(u64::from(state_room_stride)).ok_or_else(err)?;
    as_u32(state_words)?;

    let speech_deltas =
        as_u32(state_count.checked_mul(2).and_then(|v| v.checked_add(total_steps * neurons)).ok_or_else(err)?)?;
    let kv_gradients = as_u32(u64::from(speech_deltas) + ticks * 192)?;
    let grad_room_stride = as_u32(u64::from(kv_gradients) + kv_words)?;
    let grad_shared = batch_size.checked_mul(u64::from(grad_room_stride)).ok_or_else(err)?;
    let weight_gradients = as_u32(grad_shared)?;
    let adjoints = as_u32(grad_shared + synapses)?;
    let adjoints_words = batch_size.checked_mul(ticks).and_then(|v| v.checked_mul(cand_cap)).ok_or_else(err)?;
    let accumulated_weights = as_u32(u64::from(adjoints) + adjoints_words)?;
    let gradient_words = u64::from(accumulated_weights) + synapses;
    as_u32(gradient_words)?;

    let speech_logits = as_u32(ticks * cand_cap)?;
    let memory_raw = as_u32(u64::from(speech_logits) + ticks * 192)?;
    let cognitive_raw = as_u32(u64::from(memory_raw) + ticks * cand_cap)?;
    // Save the pre-reconsideration top two choices and local derivatives
    // for backpropagation. Re-ranking the adjusted logits would pick the
    // wrong candidates when predicted consequences reversed a decision.
    let rollout_words = if vnext_flags & VNextNeuralConfig::FLAG_CONSEQUENCE_ROLLOUT != 0 { ticks * 8 } else { 0 };
    let output_room_stride = as_u32(u64::from(cognitive_raw) + ticks * cand_cap + rollout_words)?;
    let metrics = as_u32(batch_size.checked_mul(u64::from(output_room_stride)).ok_or_else(err)?)?;
    let output_words = u64::from(metrics) + 4;
    as_u32(output_words)?;

    let candidate_records = as_u32(ticks * neurons)?;
    let context = as_u32(u64::from(candidate_records) + ticks * CANDIDATE_RECORD_WORDS as u64 * cand_cap)?;
    let ctx_stride = 4
        + u64::from(route_count)
        + if shared_weight_deltas { 0 } else { synapses }
        + (MAX_STRUCTURAL_EDGES as u64) * 5;
    let initial =
        as_u32(u64::from(context).checked_add(ticks.checked_mul(ctx_stride).ok_or_else(err)?).ok_or_else(err)?)?;
    let replay_speech_targets = as_u32(u64::from(initial) + neurons * 3)?;
    let kv_initial = as_u32(u64::from(replay_speech_targets) + ticks * 384)?;
    let shared_weight_deltas_base = as_u32(u64::from(kv_initial) + if kv_enabled { kv_len } else { 0 })?;
    let training_room_stride =
        as_u32(u64::from(shared_weight_deltas_base) + if shared_weight_deltas { synapses } else { 0 })?;
    let room_meta_base = as_u32(batch_size.checked_mul(u64::from(training_room_stride)).ok_or_else(err)?)?;
    let training_words = u64::from(room_meta_base) + batch_size * 3;
    as_u32(training_words)?;

    Ok(PackedLayout {
        ticks: ticks as u32,
        microsteps: microsteps as u32,
        replay: true,
        candidate_capacity: cand_cap as u32,
        context,
        route_count,
        initial,
        activity_ema: as_u32(state_count * 2)?,
        adjoints,
        memory_raw,
        cognitive_raw,
        accumulated_weights,
        gradient_scale: 1.0,
        candidate_records,
        metabolic: as_u32(state_count)?,
        metabolic_gradients: as_u32(state_count)?,
        deltas: as_u32(state_count * 2)?,
        weight_gradients,
        speech_logits,
        metrics,
        replay_speech_targets,
        vnext_flags,
        kv_state: as_u32(state_count * 3)?,
        kv_initial,
        kv_gradients,
        batch_size: batch_size as u32,
        shared_weight_deltas,
        shared_weight_deltas_base,
        room_meta_base,
        state_room_stride,
        grad_room_stride,
        output_room_stride,
        training_room_stride,
        speech_deltas,
        state_words,
        gradient_words,
        output_words,
        training_words,
        ..PackedLayout::default()
    })
}

fn estimate_replay_batch_bytes(
    phenotype: &BrainPhenotype,
    batch_size: usize,
    max_ticks: usize,
    shared_weight_deltas: bool,
    vnext: Option<&VNextReplayContext>,
) -> Result<(u64, u64), TrainingError> {
    let err = || TrainingError::from(ScaffoldContractError::PhenotypeCompile);
    let l = compute_replay_buffer_layout(
        phenotype,
        u64::try_from(batch_size).map_err(|_| err())?,
        u64::try_from(max_ticks).map_err(|_| err())?,
        shared_weight_deltas,
        vnext,
    )?;
    let w = [l.state_words, l.gradient_words, l.output_words, l.training_words];
    Ok((
        w.into_iter().max().unwrap_or(0).checked_mul(4).ok_or_else(err)?,
        w.into_iter().sum::<u64>().checked_mul(4).ok_or_else(err)?,
    ))
}

fn pack_metadata_and_layout_batch_with_vnext(
    phenotype: &BrainPhenotype,
    replay_batch: Option<&[&TrainingSequence]>,
    vnext: Option<&VNextReplayContext>,
    shared_weight_deltas: bool,
) -> Result<(Vec<u32>, PackedLayout), TrainingError> {
    let (n, syn) = (phenotype.neuron_count() as usize, phenotype.synapses().len());
    let cached = cached_phenotype_metadata(phenotype)?;
    let mut meta = cached.prefix_meta;
    let is_replay = replay_batch.is_some();
    let first_replay = replay_batch.and_then(|b| b.first().copied());

    let mut layout = if let Some(seqs) = replay_batch {
        let ticks = seqs.iter().map(|r| r.ticks.len() as u64).max().unwrap_or(0);
        let mut l = compute_replay_buffer_layout(phenotype, seqs.len() as u64, ticks, shared_weight_deltas, vnext)?;
        l.total_active_rows =
            as_u32(seqs.iter().map(|s| s.ticks.len().saturating_sub(s.burn_in_ticks)).sum::<usize>())?;
        l.burn_in_steps = seqs.iter().map(|s| s.burn_in_ticks as u32 * l.microsteps).min().unwrap_or(0);
        l.memory_gain = first_replay.map_or(0.0, |r| r.memory_candidate_gain);
        l
    } else {
        let mut l = compute_replay_buffer_layout(phenotype, 1, 1, true, None)?;
        l.replay = false;
        l
    };

    let (d_off, d_br, d_in, d_so, d_sb) = pack_dendrites(&mut meta, phenotype, first_replay)?;
    let decoder_offsets = as_u32(meta.len())?;
    meta.extend_from_slice(&cached.decoder_offset_counts);
    let decoder_ids = as_u32(meta.len())?;
    meta.extend(cached.decoder_ids_vec);
    let (vt, vi, vs, vo) = pack_vnext_sparse_edges(&mut meta, n, vnext.filter(|_| is_replay))?;

    layout.dendritic_offsets = d_off;
    layout.dendritic_branches = d_br;
    layout.dendritic_inputs = d_in;
    layout.dendritic_source_offsets = d_so;
    layout.dendritic_source_branches = d_sb;
    layout.decoder_offsets = decoder_offsets;
    layout.decoder_ids = decoder_ids;
    layout.target_offsets = cached.target_offsets;
    layout.incoming_ids = cached.incoming_ids;
    layout.source_offsets = cached.source_offsets;
    layout.outgoing_ids = cached.outgoing_ids;
    layout.synapse_records = cached.synapse_records;
    layout.dynamics = cached.dynamics;
    layout.family_biases = cached.family_biases;
    layout.speech_offsets = cached.speech_offsets;
    layout.speech_target_start =
        phenotype.candidate_decoder().motor_start() + SpeechDecoderLayoutV1::MOTOR_TARGET_OFFSET;
    layout.optimizer_v = syn as u32;
    layout.optimizer_age = as_u32(syn.checked_mul(2).ok_or(ScaffoldContractError::PhenotypeCompile)?)?;
    layout.vnext_sparse_target_offsets = vt;
    layout.vnext_sparse_incoming = vi;
    layout.vnext_sparse_source_offsets = vs;
    layout.vnext_sparse_outgoing = vo;
    Ok((meta, layout))
}

fn push_offsets(out: &mut Vec<u32>, n: usize, keys: impl Iterator<Item = u32>) -> Result<u32, TrainingError> {
    let start = as_u32(out.len())?;
    let mut counts = vec![0_u32; n + 1];
    for key in keys {
        let slot = counts.get_mut(key as usize + 1).ok_or(ScaffoldContractError::PhenotypeCompile)?;
        *slot = slot.checked_add(1).ok_or(ScaffoldContractError::PhenotypeCompile)?;
    }
    for i in 1..counts.len() {
        counts[i] = counts[i].checked_add(counts[i - 1]).ok_or(ScaffoldContractError::PhenotypeCompile)?;
    }
    out.extend(counts);
    Ok(start)
}

fn pack_dendrites(
    meta: &mut Vec<u32>,
    phenotype: &BrainPhenotype,
    replay: Option<&TrainingSequence>,
) -> Result<(u32, u32, u32, u32, u32), TrainingError> {
    let branches = replay.map_or(&[][..], |r| r.initial.dendrites.branches());
    let n = phenotype.neuron_count() as usize;
    let offsets = push_offsets(meta, n, branches.iter().map(|b| b.target))?;
    let descriptors = as_u32(meta.len())?;
    let (mut inputs, mut outgoing) = (Vec::new(), Vec::new());
    for (idx, b) in branches.iter().enumerate() {
        meta.extend_from_slice(&[
            b.target,
            b.threshold.to_bits(),
            b.output_gain.to_bits(),
            as_u32(inputs.len() / 2)?,
            as_u32(b.inputs.len())?,
        ]);
        for inp in &b.inputs {
            inputs.extend_from_slice(&[inp.source, inp.weight.to_bits()]);
            outgoing.push((inp.source, idx as u32, inp.weight.to_bits()));
        }
    }
    let input_base = as_u32(meta.len())?;
    meta.extend(inputs);
    outgoing.sort_unstable_by_key(|r| (r.0, r.1));
    let source_offsets = push_offsets(meta, n, outgoing.iter().map(|r| r.0))?;
    let source_branches = as_u32(meta.len())?;
    for (_, br, w) in outgoing {
        meta.extend_from_slice(&[br, w]);
    }
    Ok((offsets, descriptors, input_base, source_offsets, source_branches))
}

fn pack_replay_batch_with_vnext(
    sequences: &[&TrainingSequence],
    layout: PackedLayout,
    neurons: u32,
    vnext: Option<&VNextReplayContext>,
    initial_kvs: Option<&[&[f32]]>,
) -> Vec<u32> {
    let mut words = vec![0_u32; layout.training_words as usize];
    let mut running_row_offset = 0_u32;
    let n_us = neurons as usize;
    for (b, seq) in sequences.iter().enumerate() {
        let t_off = b * layout.training_room_stride as usize;
        if layout.shared_weight_deltas {
            if let Some(first) = seq.ticks.first() {
                let dst = t_off + layout.shared_weight_deltas_base as usize;
                words[dst..dst + first.effective_weight_offsets.len()]
                    .copy_from_slice(bytemuck::cast_slice(&first.effective_weight_offsets));
            }
        }
        for (ti, tick) in seq.ticks.iter().enumerate() {
            let inp = t_off + layout.inputs as usize + ti * n_us;
            words[inp..inp + n_us].copy_from_slice(bytemuck::cast_slice(&tick.encoded_inputs));
            for (ci, c) in tick.candidates.iter().enumerate() {
                let base = t_off
                    + layout.candidate_records as usize
                    + (ti * layout.candidate_capacity as usize + ci) * CANDIDATE_RECORD_WORDS;
                words[base] = 1;
                words[base + 1] = u32::from(c.family.raw());
                words[base + 2] = c.innate_bias.to_bits();
                for (lane, val) in c.decoder_inputs.iter().enumerate() {
                    words[base + if lane < 24 { 4 + lane } else { 32 + lane - 24 }] = val.to_bits();
                }
            }
            let ctx_stride = 4
                + tick.enabled_routes.len()
                + if layout.shared_weight_deltas { 0 } else { tick.effective_weight_offsets.len() }
                + MAX_STRUCTURAL_EDGES * 5;
            let base = t_off + layout.context as usize + ti * ctx_stride;
            words[base..base + 4].copy_from_slice(&[
                tick.projection_gain.to_bits(),
                tick.local_threshold_shift.to_bits(),
                tick.microstep_count,
                tick.structural_synapses.len() as u32,
            ]);
            for (i, en) in tick.enabled_routes.iter().enumerate() {
                words[base + 4 + i] = u32::from(*en);
            }
            let after_routes = base + 4 + tick.enabled_routes.len();
            let edge_base = if layout.shared_weight_deltas {
                after_routes
            } else {
                let end = after_routes + tick.effective_weight_offsets.len();
                words[after_routes..end].copy_from_slice(bytemuck::cast_slice(&tick.effective_weight_offsets));
                end
            };
            for (i, e) in tick.structural_synapses.iter().enumerate() {
                words[edge_base + i * 5..edge_base + i * 5 + 5].copy_from_slice(&[
                    e.source,
                    e.target,
                    e.route,
                    e.cadence,
                    e.effective_weight.to_bits(),
                ]);
            }
        }
        let init = t_off + layout.initial as usize;
        words[init..init + n_us].copy_from_slice(bytemuck::cast_slice(&seq.initial.activations));
        words[init + n_us..init + 2 * n_us].copy_from_slice(bytemuck::cast_slice(&seq.initial.metabolic_load));
        words[init + 2 * n_us..init + 3 * n_us].copy_from_slice(bytemuck::cast_slice(&seq.initial.activity_ema));
        if layout.kv_enabled() {
            let kv = initial_kvs.map(|kvs| kvs[b]).or_else(|| vnext.map(|c| c.initial_kv_scratchpad.as_slice()));
            if let Some(kv) = kv {
                let dst = t_off + layout.kv_initial as usize;
                words[dst..dst + kv.len()].copy_from_slice(bytemuck::cast_slice(kv));
            }
        }
        if layout.room_meta_base != 0 {
            let at = layout.room_meta_base as usize + b * 3;
            words[at..at + 3].copy_from_slice(&[
                seq.ticks.len() as u32,
                seq.burn_in_ticks as u32 * layout.microsteps,
                running_row_offset,
            ]);
            running_row_offset += (seq.ticks.len() - seq.burn_in_ticks) as u32;
        }
    }
    words
}

fn build_single_step_header_with_vnext(
    phenotype: &BrainPhenotype,
    l: PackedLayout,
    cfg: AdamWConfig,
    optimizer_step: u32,
    vnext: Option<&VNextReplayContext>,
    step: u32,
) -> Result<[u32; HEADER_WORDS], TrainingError> {
    let total_steps = l.microsteps.checked_mul(l.ticks).ok_or(ScaffoldContractError::PhenotypeCompile)?;
    let recurrent =
        phenotype.synapses().iter().filter(|s| matches!(s.kind(), CompiledSynapseKind::Recurrent)).count() as u32;
    let vcfg = vnext.map(|c| c.config).unwrap_or_default();
    let schema = if phenotype.candidate_decoder().memory_channel().map(|p| p.schema_version()) == Some(2) {
        2
    } else {
        TRAINER_SCHEMA_VERSION
    };
    let mut h = [0_u32; HEADER_WORDS];
    h[..90].copy_from_slice(&[
        schema,
        phenotype.neuron_count(),
        phenotype.synapses().len() as u32,
        recurrent,
        l.microsteps,
        l.ticks,
        total_steps,
        step,
        step % l.microsteps,
        step / l.microsteps,
        optimizer_step,
        l.speech_offsets,
        l.target_offsets,
        l.incoming_ids,
        l.source_offsets,
        l.outgoing_ids,
        l.synapse_records,
        l.dynamics,
        l.inputs,
        l.targets,
        l.target_weights,
        l.candidate_records,
        l.activations,
        l.metabolic,
        l.activation_gradients,
        l.metabolic_gradients,
        l.deltas,
        l.weight_gradients,
        l.candidate_logits,
        l.metrics,
        l.optimizer_v,
        cfg.learning_rate.to_bits(),
        cfg.beta1.to_bits(),
        cfg.beta2.to_bits(),
        cfg.epsilon.to_bits(),
        cfg.weight_decay.to_bits(),
        cfg.gradient_clip.to_bits(),
        l.speech_target_start,
        l.family_biases,
        CANDIDATE_FEATURE_COUNT,
        l.speech_logits,
        u32::from(l.replay),
        l.context,
        l.route_count,
        l.dendritic_offsets,
        l.dendritic_branches,
        l.dendritic_inputs,
        l.dendritic_source_offsets,
        l.dendritic_source_branches,
        l.initial,
        l.activity_ema,
        l.candidate_capacity,
        u32::from(l.replay),
        l.adjoints,
        l.decoder_offsets,
        l.decoder_ids,
        l.memory_gain.to_bits(),
        l.burn_in_steps,
        l.memory_raw,
        l.cognitive_raw,
        l.accumulated_weights,
        l.gradient_scale.to_bits(),
        l.optimizer_age,
        l.replay_speech_targets,
        l.vnext_flags,
        vcfg.inner_speech_gain.to_bits(),
        vcfg.lexical_mirror_gain.to_bits(),
        vcfg.kv_decay.to_bits(),
        vcfg.kv_write_gain.to_bits(),
        vcfg.kv_read_gain.to_bits(),
        vcfg.kv_write_gate_neuron,
        vcfg.kv_reset_gate_neuron,
        l.vnext_sparse_target_offsets,
        l.vnext_sparse_incoming,
        l.vnext_sparse_source_offsets,
        l.vnext_sparse_outgoing,
        l.kv_state,
        l.kv_initial,
        l.kv_gradients,
        l.batch_size,
        u32::from(l.shared_weight_deltas),
        l.shared_weight_deltas_base,
        l.room_meta_base,
        l.state_room_stride,
        l.grad_room_stride,
        l.output_room_stride,
        l.training_room_stride,
        l.speech_deltas,
        vcfg.consequence_rollout_gain.to_bits(),
        vcfg.ponder_conflict_margin.to_bits(),
    ]);
    Ok(h)
}

fn build_step_headers_with_vnext(
    phenotype: &BrainPhenotype,
    layout: PackedLayout,
    config: AdamWConfig,
    optimizer_step: u32,
    vnext: Option<&VNextReplayContext>,
) -> Result<Vec<u32>, TrainingError> {
    let total = layout.microsteps.checked_mul(layout.ticks).ok_or(ScaffoldContractError::PhenotypeCompile)?;
    let base = build_single_step_header_with_vnext(phenotype, layout, config, optimizer_step, vnext, 0)?;
    let mut headers = Vec::with_capacity(total as usize * HEADER_WORDS);
    for step in 0..total {
        let mut h = base;
        h[7] = step;
        h[8] = step % layout.microsteps;
        h[9] = step / layout.microsteps;
        headers.extend_from_slice(&h);
    }
    Ok(headers)
}

fn as_u32(value: impl TryInto<u32>) -> Result<u32, TrainingError> {
    value.try_into().map_err(|_| ScaffoldContractError::PhenotypeCompile.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::*;

    #[test]
    fn shaders_metadata_reused_layout_and_packed_readback_invariants() {
        for (wgsl, caps) in [
            (TRAINER_WGSL, naga::valid::Capabilities::empty()),
            (crate::PPO_WGSL, naga::valid::Capabilities::all()),
            (crate::CRITIC_RESIDUAL_WGSL, naga::valid::Capabilities::all()),
        ] {
            let module = naga::front::wgsl::parse_str(wgsl).unwrap();
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps).validate(&module).unwrap();
        }
        for signed in [false, true] {
            let g = BrainGenome::scaffold(0x2048_2026, BrainCapacityClass::N2048_ID);
            let d = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(1.).unwrap());
            let (p, _) = if signed {
                PhenotypeCompiler::compile_n2048_signed_motor_v3_graph(g, d, SensorProfile::GroundedObjectSlotsV1)
            } else {
                PhenotypeCompiler::compile_n2048_anchored_v2_graph(g, d, SensorProfile::GroundedObjectSlotsV1)
            }
            .unwrap();
            let (meta, layout) = pack_metadata_and_layout(&p, None).unwrap();
            for (i, s) in p.synapses().iter().enumerate() {
                let proj = p.projections()[s.route_index() as usize].projection_type();
                let expected = match (s.kind(), proj) {
                    (CompiledSynapseKind::Recurrent, ProjectionType::MotorProposal) => {
                        if signed {
                            0
                        } else {
                            2
                        }
                    }
                    (CompiledSynapseKind::Recurrent, ProjectionType::Homeostatic) => 2,
                    (_, ProjectionType::LateralInhibition) => 1,
                    _ => 0,
                };
                assert_eq!(meta[layout.synapse_records as usize + i * 8 + 7], expected);
            }
            if !signed {
                let n = p.neuron_count() as usize;
                let tick = crate::TrainingReplayTick {
                    encoded_inputs: vec![0.0; n],
                    projection_gain: 1.0,
                    local_threshold_shift: 0.0,
                    microstep_count: 0,
                    enabled_routes: vec![false; p.projections().len()],
                    effective_weight_offsets: vec![0.0; p.synapses().len()],
                    structural_synapses: Vec::new(),
                    candidates: vec![crate::TrainingReplayCandidate {
                        memory_readout: None,
                        family: CandidateActionFamily::Approach,
                        decoder_inputs: [0.0; 54],
                        innate_bias: 0.0,
                    }],
                };
                let mut replay = TrainingSequence {
                    phenotype_hash: p.phenotype_hash(),
                    initial: crate::TrainingInitialState {
                        activations: vec![0.0; n],
                        activity_ema: vec![0.0; n],
                        metabolic_load: vec![0.0; n],
                        dendrites: Default::default(),
                    },
                    ticks: vec![tick; 4],
                    burn_in_ticks: 0,
                    memory_candidate_gain: p
                        .candidate_decoder()
                        .memory_channel()
                        .map_or(0.0, |m| m.max_candidate_gain()),
                };
                let (m0, mut reused) = pack_metadata_and_layout(&p, Some(&replay)).unwrap();
                for burn_in in [2, 0, 3] {
                    replay.burn_in_ticks = burn_in;
                    reused.refresh_replay_parameters(&replay, p.microstep_count());
                    let (m1, fresh) = pack_metadata_and_layout(&p, Some(&replay)).unwrap();
                    assert_eq!(m0, m1);
                    assert_eq!(
                        build_step_headers_with_vnext(&p, reused, AdamWConfig::default(), 17, None).unwrap(),
                        build_step_headers_with_vnext(&p, fresh, AdamWConfig::default(), 17, None).unwrap()
                    );
                }
            }
        }
        let layout = checkpoint_readback::CheckpointReadbackLayout::new(3, 48).unwrap();
        let good = [
            (-0.0_f32).to_bits(),
            1.25_f32.to_bits(),
            (-2.5_f32).to_bits(),
            0,
            1,
            f32::MIN_POSITIVE.to_bits(),
            0,
            f32::MAX.to_bits(),
            0,
            0,
            0x7fc0_0001,
            u32::MAX,
        ];
        let bytes: Vec<u8> = good.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let decoded = layout.decode(&bytes).unwrap();
        let words = decoded
            .weights
            .into_iter()
            .chain(decoded.first_moment)
            .chain(decoded.second_moment)
            .map(f32::to_bits)
            .chain(decoded.update_ages);
        assert!(words.eq(good));
        assert!(layout.decode(&bytes[..47]).is_err());
        assert!(layout.validate_source_sizes(12, 36).is_ok());
        assert!(layout.validate_source_sizes(11, 36).is_err());
        assert!(layout.validate_source_sizes(12, 35).is_err());
        for (count, limit) in [(0, 48), (3, 47), (usize::MAX, 48)] {
            assert!(checkpoint_readback::CheckpointReadbackLayout::new(count, limit).is_err());
        }
        for bad in [0x7f80_0000_u32, 0xff80_0000, 0x7fc0_0001] {
            for pos in 0..9 {
                let mut words = [0_u32; 12];
                words[pos] = bad;
                let b: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
                assert!(matches!(layout.decode(&b), Err(TrainingError::MalformedReadback)));
            }
        }
    }

    #[test]
    fn framework_mask_v1_locks_protected_core_and_supports_approach_steer() {
        let cap = BrainCapacityClass::n2048();
        let g = BrainGenome::scaffold(0x564E_2048, cap.id());
        let d = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
        let native =
            PhenotypeCompiler::compile_testing_procedural_baseline(&g, &cap, &d, SensorProfile::GroundedObjectSlotsV1)
                .unwrap();
        let source = FoundationWeightAsset::from_phenotype_for_genetic_birth(&native).unwrap();
        let (p, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(g, d, source).unwrap();
        let locked = p
            .synapses()
            .iter()
            .position(|s| matches!(s.kind(), CompiledSynapseKind::Recurrent) && s.target() == 1985)
            .unwrap_or(0);
        let mask_json = serde_json::json!({
            "schema": "qualia.framework_mask.v1",
            "protected_neurons": {
                "motor_protected": [1784, 1791, 1799, 1809],
                "all_protected_ids": [1600, 1648, 1776, 1778, 1781, 1782, 1783, 1784, 1785, 1788, 1789, 1791, 1799, 1809]
            },
            "protected_decoder_edits": [{ "index": locked, "lock": "freeze" }]
        }).to_string();
        let strict = StageTrainableMask::from_framework_mask_json(&p, &mask_json).unwrap();
        let steer = StageTrainableMask::from_framework_mask_json_with_options(&p, &mask_json, true).unwrap();
        assert!(strict.trainable_count() > 0 && !strict.is_trainable(locked));
        assert!(steer.trainable_count() > strict.trainable_count());
        for (_, syn) in p.synapses().iter().enumerate().filter(|(i, _)| steer.is_trainable(*i)) {
            match syn.kind() {
                CompiledSynapseKind::Recurrent => {
                    assert!(![1600, 1648, 1781, 1784, 1785, 1791, 1799, 1809].contains(&syn.target()));
                    assert!(!(1728..1744).contains(&syn.target()) && !(1840..1888).contains(&syn.target()));
                }
                CompiledSynapseKind::Decoder(c) => {
                    assert_ne!(c.head(), DecoderHeadKind::SpeechPayload);
                    assert!(![1781, 1784, 1785, 1791, 1799, 1809].contains(&syn.source()));
                }
            }
        }
    }

    #[cfg(all(feature = "gpu-tests", feature = "cpu-backend"))]
    #[test]
    fn wgsl_vnext_forward_and_bptt_match_cpu() {
        let cap = BrainCapacityClass::n2048();
        let g = BrainGenome::scaffold(0x564E_2048, cap.id());
        let d = DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(0.8).unwrap());
        let native =
            PhenotypeCompiler::compile_testing_procedural_baseline(&g, &cap, &d, SensorProfile::GroundedObjectSlotsV1)
                .unwrap();
        let source = FoundationWeightAsset::from_phenotype_for_genetic_birth(&native).unwrap();
        let (p, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(g, d, source.clone()).unwrap();
        let n = p.neuron_count() as usize;
        let vnext = VNextReplayContext {
            config: VNextNeuralConfig {
                gated_only_dendritic_atp: true,
                max_ponder_microsteps: 6,
                silent_inner_speech: true,
                inner_speech_gain: 0.15,
                kv_scratchpad_enabled: true,
                kv_decay: 0.988,
                kv_write_gain: 4.0,
                kv_read_gain: 0.8,
                kv_write_gate_neuron: 1648,
                kv_reset_gate_neuron: 1649,
                lexical_mirror_enabled: true,
                lexical_mirror_gain: 0.25,
                ..Default::default()
            },
            sparse_edges: vec![(0, 1600, 0.2), (1600, 1776, 0.3)],
            initial_kv_scratchpad: vec![0.05; VNEXT_KV_LEN],
        };
        let mut encoded = vec![0.0_f32; n];
        encoded[0] = 0.6;
        encoded[1648] = 0.9;
        let tick = crate::TrainingReplayTick {
            encoded_inputs: encoded,
            projection_gain: 1.0,
            local_threshold_shift: 0.0,
            microstep_count: 6,
            enabled_routes: vec![true; p.projections().len()],
            effective_weight_offsets: vec![0.0; p.synapses().len()],
            structural_synapses: Vec::new(),
            candidates: vec![crate::TrainingReplayCandidate {
                memory_readout: None,
                family: CandidateActionFamily::Approach,
                decoder_inputs: [0.1; 54],
                innate_bias: 0.0,
            }],
        };
        let seq = TrainingSequence {
            phenotype_hash: p.phenotype_hash(),
            initial: crate::TrainingInitialState {
                activations: vec![0.0; n],
                activity_ema: vec![0.0; n],
                metabolic_load: vec![0.0; n],
                dendrites: Default::default(),
            },
            ticks: vec![tick; 2],
            burn_in_ticks: 0,
            memory_candidate_gain: p.candidate_decoder().memory_channel().map_or(0.0, |m| m.max_candidate_gain()),
        };
        let mask = StageTrainableMask::from_synapse_indices(&p, &[0]).unwrap();
        let mut trainer = FoundationTrainer::new_required(p.clone(), source, mask, AdamWConfig::default()).unwrap();
        trainer.set_vnext_context(Some(vnext.clone())).unwrap();
        let gpu_eval = trainer.evaluate_replay(&seq).unwrap();
        let graph = crate::cpu::replay::SparseGraph::new(&p);
        let mut kv = vnext.initial_kv_scratchpad.clone();
        let weights: Vec<f32> = p.synapses().iter().map(|s| s.genetic_weight()).collect();
        let cpu_tape =
            graph.forward_with_vnext(&p, &weights, &seq, &vnext.config, &vnext.sparse_edges, &mut kv).unwrap();
        let max_err = gpu_eval.final_activations[1]
            .iter()
            .zip(&cpu_tape.evaluation.final_activations[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1.0e-4, "vNext GPU/CPU final activation mismatch: {max_err}");
        let gpu_kv = trainer.read_final_kv_scratchpad().unwrap();
        let kv_err = gpu_kv.iter().zip(&kv).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(kv_err < 1.0e-4, "vNext GPU/CPU KV mismatch: {kv_err}");
        // Force a nonzero consequence residual and keep three well
        // separated choices so the top-two membership is locally constant.
        let mut trial = seq;
        for t in &mut trial.ticks {
            t.encoded_inputs.fill(0.2);
            t.encoded_inputs[944..968].fill(0.65);
            let mut lower = t.candidates[0].clone();
            lower.innate_bias = -3.;
            let mut third = lower.clone();
            third.innate_bias = -6.;
            t.candidates.extend([lower, third]);
        }
        let mut context = vnext;
        context.config.consequence_rollout_enabled = true;
        context.config.consequence_rollout_gain = 3.;
        let adjoints = vec![vec![1., 0., 0.]; 2];
        let evaluate = |trainer: &mut FoundationTrainer, ctx: &VNextReplayContext| {
            trainer.set_vnext_context(Some(ctx.clone())).unwrap();
            let gpu = trainer.evaluate_replay(&trial).unwrap();
            let cpu = graph
                .forward_with_vnext(
                    &p,
                    &weights,
                    &trial,
                    &ctx.config,
                    &ctx.sparse_edges,
                    &mut ctx.initial_kv_scratchpad.clone(),
                )
                .unwrap();
            for (left, right) in
                gpu.candidate_logits.iter().flatten().zip(cpu.evaluation.candidate_logits.iter().flatten())
            {
                assert!((left - right).abs() < 2e-4, "replay logits {left} and {right}");
            }
            (gpu, trainer.probe_replay_gradients(&trial, &adjoints).unwrap())
        };
        context.config.ponder_conflict_margin = 0.01;
        let (quiet, without) = evaluate(&mut trainer, &context);
        context.config.ponder_conflict_margin = 5.;
        let (active, with) = evaluate(&mut trainer, &context);
        for (a, b) in active.candidate_logits.iter().zip(&quiet.candidate_logits) {
            assert!((a[0] - b[0]).abs() > 0.0001 && (a[1] - b[1]).abs() > 0.0001);
            assert_eq!(a[2], b[2]);
        }
        // Check the actual derivative against the change in replayed
        // logits when a single temporal afferent is nudged either way.
        let (id, delta) = p
            .synapses()
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s.kind(), CompiledSynapseKind::Recurrent) && (896..968).contains(&s.target()))
            .map(|(i, _)| (i, (with.gradients[i] - without.gradients[i]).abs()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(delta > 1e-5, "consequence derivative never reached afferents");
        let objective = |offset| {
            let mut perturbed = weights.clone();
            perturbed[id] += offset;
            graph
                .forward_with_vnext(
                    &p,
                    &perturbed,
                    &trial,
                    &context.config,
                    &context.sparse_edges,
                    &mut context.initial_kv_scratchpad.clone(),
                )
                .unwrap()
                .evaluation
                .candidate_logits
                .iter()
                .map(|row| row[0])
                .sum::<f32>()
        };
        let numerical = (objective(0.005) - objective(-0.005)) / 0.01;
        let analytic = with.gradients[id];
        assert!(
            (numerical - analytic).abs() < 0.001 + analytic.abs() * 0.01,
            "afferent {id}: {numerical} vs {analytic}"
        );
    }
}

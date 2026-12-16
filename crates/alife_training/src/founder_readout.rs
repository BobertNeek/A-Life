//! Offline readout optimization over validated production GPU observations.
use alife_core::*;
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile, GpuSelectorDiagnosticReceipt};
use alife_runtime::{GpuAuthoritativeSession, GpuSessionConsumerKind};
use std::cell::RefCell;
use std::collections::BTreeSet;
use wgpu::BufferUsages;

use crate::{gpu_util, TrainingError};

#[derive(Debug, Clone)]
pub struct ProductionReadoutExample {
    phenotype_hash: PhenotypeHash,
    coefficients: Vec<[f32; 4]>,
    biases: [f32; 2],
}

fn invalid() -> TrainingError {
    ScaffoldContractError::InvalidDecisionEvidence.into()
}

fn readout_ids(p: &BrainPhenotype) -> Vec<usize> {
    p.synapses()
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::ActionCandidate)
                .then_some(i)
        })
        .collect()
}

impl ProductionReadoutExample {
    pub fn from_diagnostic(
        p: &BrainPhenotype,
        frame: &PerceptionFrame,
        receipt: &GpuSelectorDiagnosticReceipt,
        preferred: u16,
        rejected: u16,
    ) -> Result<Self, TrainingError> {
        frame.validate_contract()?;
        receipt.validate_contract()?;
        if preferred == rejected
            || receipt.frame_digest != frame.frame_digest()
            || receipt.phenotype_hash != p.phenotype_hash()
        {
            return Err(invalid());
        }
        let ids = readout_ids(p);
        let (mut coefficients, mut biases) = (vec![[0.0; 4]; ids.len()], [0.0; 2]);
        for (side, index) in [preferred, rejected].into_iter().enumerate() {
            let cand = frame.candidates().get(usize::from(index)).ok_or_else(invalid)?;
            let row = receipt.candidates.get(usize::from(index)).ok_or_else(invalid)?;
            let fam =
                p.candidate_decoder().families().iter().find(|f| f.family() == cand.family).ok_or_else(invalid)?;
            if (fam.decoder_synapse_count() != 0 && !receipt.requested_candidate_indices.contains(&index))
                || row.action_id != cand.action_id
                || row.family != cand.family
                || row.target != cand.target
                || row.memory_context_delta != Some(0.0)
                || row.decoder_family_bias.to_bits()
                    != (fam.bias() + fam.innate_contribution(frame.homeostasis().drives, cand.features)).to_bits()
            {
                return Err(invalid());
            }
            let expected: BTreeSet<_> = ids.iter().copied()
                .filter(|&id| matches!(p.synapses()[id].kind(), CompiledSynapseKind::Decoder(c) if c.family() == cand.family)).collect();
            let mut observed = BTreeSet::new();
            for val in &row.contributions {
                let id = val.global_synapse_id as usize;
                let syn = p.synapses().get(id).ok_or_else(invalid)?;
                let CompiledSynapseKind::Decoder(coord) = syn.kind() else {
                    return Err(invalid());
                };
                if !expected.contains(&id)
                    || !observed.insert(id)
                    || coord.input_lane() != val.input_lane
                    || coord.motor_index() != val.motor_index
                    || val.genetic.to_bits() != syn.genetic_weight().to_bits()
                    || val.alpha.to_bits() != syn.alpha().to_bits()
                    || val.lifetime != 0.0
                    || val.fast != 0.0
                    || cand.features.0.get(usize::from(val.input_lane)).map(|f| f.to_bits())
                        != Some(val.feature.to_bits())
                {
                    return Err(invalid());
                }
                let off = ids.binary_search(&id).map_err(|_| invalid())?;
                coefficients[off][side * 2] = val.motor;
                coefficients[off][side * 2 + 1] = val.feature;
            }
            if observed != expected {
                return Err(invalid());
            }
            biases[side] = row.decoder_family_bias;
        }
        Ok(Self { phenotype_hash: p.phenotype_hash(), coefficients, biases })
    }
}

pub struct Nano512ReadoutTrainer {
    session: GpuAuthoritativeSession,
    baseline: BrainPhenotype,
    initial: FoundationWeightAsset,
    ids: Vec<usize>,
    pairs: u32,
    weights: wgpu::Buffer,
    metrics: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    evaluate: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    staging: RefCell<gpu_util::StagingPool>,
}

impl Nano512ReadoutTrainer {
    pub fn new_required(
        baseline: BrainPhenotype,
        initial: FoundationWeightAsset,
        examples: &[ProductionReadoutExample],
        rate: f32,
    ) -> Result<Self, TrainingError> {
        if examples.is_empty() || !rate.is_finite() || !(0.0..=1.0).contains(&rate) || rate == 0.0 {
            return Err(ScaffoldContractError::ScalarOutOfRange.into());
        }
        let (phenotype, _) = PhenotypeCompiler::compile_nano512_readout_candidate(&initial)?;
        FoundationWeightAsset::from_trained_weights(
            &baseline,
            initial.weights().to_vec(),
            TrainingStageManifest::new(1, 1, 1),
        )?;
        let ids = readout_ids(&baseline);
        if examples.iter().any(|e| e.phenotype_hash != phenotype.phenotype_hash() || e.coefficients.len() != ids.len())
        {
            return Err(invalid());
        }
        let pairs = u32::try_from(examples.len()).map_err(|_| invalid())?;
        let coeffs: Vec<[f32; 4]> = examples.iter().flat_map(|e| e.coefficients.iter().copied()).collect();
        let biases: Vec<[f32; 2]> = examples.iter().map(|e| e.biases).collect();
        let genes: Vec<f32> = ids.iter().map(|&id| initial.weights()[id]).collect();
        let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?;
        let session = GpuAuthoritativeSession::new(backend, GpuSessionConsumerKind::Training);
        let (device, _) = session.backend().offline_training_device_queue()?;
        let limits = device.limits();
        if coeffs.len() as u64 * 16 > limits.max_storage_buffer_binding_size
            || pairs.div_ceil(64) > limits.max_compute_workgroups_per_dimension
        {
            return Err(invalid());
        }
        let params = gpu_util::buffer_init(
            device,
            "founder-readout-parameters",
            &[pairs, ids.len() as u32, rate.to_bits(), 0],
            BufferUsages::UNIFORM,
        );
        let coeffs_buf = gpu_util::buffer_init(device, "founder-readout-observations", &coeffs, BufferUsages::STORAGE);
        let biases_buf = gpu_util::buffer_init(device, "founder-readout-biases", &biases, BufferUsages::STORAGE);
        let weights = gpu_util::buffer_init(
            device,
            "founder-readout-genes",
            &genes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let metrics = gpu_util::zero_buffer(
            device,
            "founder-readout-metrics",
            u64::from(pairs) * 16,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let bgl = gpu_util::bind_group_layout(
            device,
            "founder-readout",
            &[wgpu::BufferBindingType::Uniform, ro, ro, rw, rw],
            None,
        );
        let bind_group = gpu_util::bind_group(
            device,
            "founder-readout",
            &bgl,
            &[&params, &coeffs_buf, &biases_buf, &weights, &metrics],
        );
        let pl = gpu_util::pipeline_layout(device, "founder-readout", &bgl);
        let module =
            gpu_util::shader_module(device, "founder-readout", include_str!("../shaders/founder_readout.wgsl"));
        Ok(Self {
            baseline,
            initial,
            ids,
            pairs,
            weights,
            metrics,
            bind_group,
            evaluate: gpu_util::compute_pipeline(device, &pl, &module, "evaluate"),
            update: gpu_util::compute_pipeline(device, &pl, &module, "update"),
            session,
            staging: RefCell::new(gpu_util::StagingPool::new("founder-readout-readback")),
        })
    }

    fn dispatch(&self, enc: &mut wgpu::CommandEncoder, pipe: &wgpu::ComputePipeline, count: u32) {
        gpu_util::dispatch_compute(enc, pipe, &self.bind_group, &[], [count.div_ceil(64), 1, 1], "founder-readout");
    }

    pub fn train_steps(&mut self, steps: u32) -> Result<(), TrainingError> {
        if steps > 4096 {
            return Err(ScaffoldContractError::ScalarOutOfRange.into());
        }
        let (device, queue) = self.session.backend().offline_training_device_queue()?;
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..steps {
            self.dispatch(&mut enc, &self.evaluate, self.pairs);
            self.dispatch(&mut enc, &self.update, self.ids.len() as u32);
        }
        queue.submit(Some(enc.finish()));
        Ok(())
    }

    pub fn loss(&self) -> Result<f32, TrainingError> {
        let (device, queue) = self.session.backend().offline_training_device_queue()?;
        let mut enc = device.create_command_encoder(&Default::default());
        self.dispatch(&mut enc, &self.evaluate, self.pairs);
        queue.submit(Some(enc.finish()));
        let vals = self.readback(&self.metrics, self.pairs as usize * 4)?;
        Ok(vals.as_chunks::<4>().0.iter().map(|v| v[0]).sum::<f32>() / self.pairs as f32)
    }

    pub fn export_candidate(&self, stage: TrainingStageManifest) -> Result<FoundationWeightAsset, TrainingError> {
        let vals = self.readback(&self.weights, self.ids.len())?;
        let mut weights = self.initial.weights().to_vec();
        for (&id, v) in self.ids.iter().zip(vals) {
            weights[id] = v;
        }
        let candidate = FoundationWeightAsset::from_trained_weights(&self.baseline, weights, stage)?;
        PhenotypeCompiler::compile_nano512_readout_candidate(&candidate)?;
        Ok(candidate)
    }

    fn readback(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<f32>, TrainingError> {
        self.staging.borrow_mut().read_finite_f32(&self.session, src, 0, count)
    }
}

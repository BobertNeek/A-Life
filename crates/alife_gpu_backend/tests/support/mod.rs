//! Shared GPU fixtures and bounded readback helpers.
#![allow(dead_code)] // Shared by integration targets that intentionally use disjoint helpers.

pub mod scaling;

use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, AlphaMask, BodySnapshot, BrainCapacityClass, BrainGenome,
    BrainPhenotype, CandidateActionFamily, CandidateFeatureVector, CandidateObservationRef, Confidence,
    DevelopmentState, DurationTicks, GroundedObjectSlotV1, HomeostaticSnapshot, LobeKind, NormalizedScalar, OrganismId,
    PerceptionFrame, PhenotypeCompiler, PlasticityGenomeParameters, Pose, SensorChannelGene, SensorChannelKind,
    SensorProfile, SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, Tick, TrackedObjectId,
    Vec3f, Velocity,
};

pub fn n512_phenotype(seed: u64) -> BrainPhenotype {
    n512_phenotype_at_maturation(seed, 0.35)
}

pub fn n512_phenotype_at_maturation(seed: u64, maturation: f32) -> BrainPhenotype {
    n512_phenotype_for_profile_at_maturation(seed, maturation, SensorProfile::PrivilegedAffordanceV1)
}

pub fn n512_phenotype_for_profile_at_maturation(
    seed: u64,
    maturation: f32,
    sensor_profile: SensorProfile,
) -> BrainPhenotype {
    let capacity = BrainCapacityClass::n512();
    phenotype_for_capacity_at_maturation(capacity, seed, maturation, sensor_profile)
}

pub fn phenotype_for_capacity_at_maturation(
    capacity: BrainCapacityClass,
    seed: u64,
    maturation: f32,
    sensor_profile: SensorProfile,
) -> BrainPhenotype {
    let genome = BrainGenome::scaffold(seed, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(maturation).unwrap());
    PhenotypeCompiler::compile(&genome, &capacity, &development, sensor_profile).unwrap()
}

pub fn controlled_n512_phenotype_at_maturation(maturation: f32) -> BrainPhenotype {
    // Seed 13 is the checked-in deterministic fixture with the required
    // Idle/Inspect motor self-loop at every maturation used by these tests.
    n512_phenotype_at_maturation(13, maturation)
}

pub fn controlled_sensory_n512_phenotype() -> BrainPhenotype {
    // Seed 15 is the checked-in deterministic fixture with the required
    // encoded two-hop sensory-to-motor path.
    n512_phenotype_at_maturation(15, 0.35)
}

pub fn controlled_learning_n512_phenotype(modulator_sign: f32) -> BrainPhenotype {
    let capacity = BrainCapacityClass::n512();
    let parameters =
        PlasticityGenomeParameters::try_new_v1(0.95, 1.0, 0.0, 0.25, modulator_sign, -2.0, 2.0, 0.5, 4.0, 0.5).unwrap();
    // Seed 42 is the deterministic procedural N512 fixture whose unmodified
    // production graph yields a nonzero candidate logit for the learning frame.
    let mut genome = BrainGenome::scaffold(42, capacity.id()).with_plasticity_parameters(parameters).unwrap();
    genome.alpha_mask = AlphaMask::default_for_projection(NormalizedScalar::new(1.0).unwrap());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    PhenotypeCompiler::compile(&genome, &capacity, &development, SensorProfile::PrivilegedAffordanceV1).unwrap()
}

pub fn heterogeneous_n512_phenotypes() -> [BrainPhenotype; 2] {
    let capacity = BrainCapacityClass::n512();
    let baseline_genome = BrainGenome::scaffold(9, capacity.id());
    let development = DevelopmentState::new(baseline_genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let baseline =
        PhenotypeCompiler::compile(&baseline_genome, &capacity, &development, SensorProfile::PrivilegedAffordanceV1)
            .unwrap();

    let mut changed_genome = baseline_genome;
    changed_genome.sparse_density_priors[0].density = NormalizedScalar::new(0.08).unwrap();
    changed_genome.sensor_layout.channels.push(SensorChannelGene {
        kind: SensorChannelKind::Hearing,
        receptor_count: 8,
        target_lobe: LobeKind::SocialCommunication,
        enabled_at_maturation: 0,
    });
    let changed =
        PhenotypeCompiler::compile(&changed_genome, &capacity, &development, SensorProfile::PrivilegedAffordanceV1)
            .unwrap();

    assert_ne!(baseline.phenotype_hash(), changed.phenotype_hash());
    assert_ne!(baseline.sensor_encoder().assignments(), changed.sensor_encoder().assignments());
    assert_ne!(
        baseline.projections().iter().map(|projection| projection.synapse_range()).collect::<Vec<_>>(),
        changed.projections().iter().map(|projection| projection.synapse_range()).collect::<Vec<_>>()
    );
    assert_ne!(baseline.candidate_decoder(), changed.candidate_decoder());
    [baseline, changed]
}

pub fn perception_frame(organism_raw: u64, nonzero: bool, candidate_count: usize) -> PerceptionFrame {
    perception_frame_for_profile(organism_raw, SensorProfile::PrivilegedAffordanceV1, nonzero, candidate_count)
}

pub fn perception_frame_for_profile(
    organism_raw: u64,
    sensor_profile: SensorProfile,
    nonzero: bool,
    candidate_count: usize,
) -> PerceptionFrame {
    perception_frame_for_profile_at_tick(organism_raw, 77 + organism_raw, sensor_profile, nonzero, candidate_count)
}

pub fn perception_frame_for_profile_at_tick(
    organism_raw: u64,
    tick_raw: u64,
    sensor_profile: SensorProfile,
    nonzero: bool,
    candidate_count: usize,
) -> PerceptionFrame {
    assert!((1..=2).contains(&candidate_count));
    let organism_id = OrganismId(organism_raw);
    let tick = Tick::new(tick_raw);
    let mut channels = SensoryChannels::ZERO;
    let translation = if nonzero {
        if sensor_profile == SensorProfile::PrivilegedAffordanceV1 {
            channels.visual_affordance[0] = 0.75;
            channels.visual_affordance[1] = 0.25;
        }
        channels.auditory_acoustic[0] = 0.5;
        channels.novelty_signal = NormalizedScalar::new(0.6).unwrap();
        Vec3f::new(0.25, -0.5, 0.75)
    } else {
        Vec3f::ZERO
    };
    let sensory = SensorySnapshot::new(organism_id, tick, Vec3f::ZERO, channels, Default::default()).unwrap();
    let grounded_object_slots =
        if matches!(sensor_profile, SensorProfile::GroundedObjectSlotsV1 | SensorProfile::GroundedTerrainObjectPortsV2)
        {
            (0..candidate_count)
                .map(|index| GroundedObjectSlotV1 {
                    slot_index: index as u16,
                    tracked_object_id: TrackedObjectId(organism_raw * 16 + index as u64 + 1),
                    bearing: if nonzero { [0.5 + index as f32 * 0.1, 0.0] } else { [0.0; 2] },
                    distance: 0.25,
                    relative_velocity: [0.0; 3],
                    color: [0.0; 3],
                    material: [0.0; 3],
                    shape: [0.0; 3],
                    chemical: [0.0; 3],
                    contact: 0.0,
                    proprioception: [0.0; 2],
                    temperature: 0.0,
                    terrain: [0.0; 2],
                    confidence: Confidence::new(0.8).unwrap(),
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
    let candidates = (0..candidate_count)
        .map(|index| {
            let features = if matches!(
                sensor_profile,
                SensorProfile::GroundedObjectSlotsV1 | SensorProfile::GroundedTerrainObjectPortsV2
            ) {
                grounded_object_slots[index].candidate_features().unwrap()
            } else {
                let mut features = CandidateFeatureVector::zero();
                if nonzero {
                    features.0[index] = 0.5 + index as f32 * 0.1;
                }
                features
            };
            ActionCandidate::new(
                index as u16,
                ActionId(4 + index as u32),
                ActionKind::Inspect,
                CandidateActionFamily::Inspect,
                if matches!(
                    sensor_profile,
                    SensorProfile::GroundedObjectSlotsV1 | SensorProfile::GroundedTerrainObjectPortsV2
                ) {
                    CandidateObservationRef::ObjectSlot(index as u16)
                } else {
                    CandidateObservationRef::None
                },
                ActionTarget::NONE,
                features,
                Confidence::new(0.8).unwrap(),
                NormalizedScalar::new(0.1).unwrap(),
                DurationTicks::new(1),
                DurationTicks::new(1),
            )
            .unwrap()
        })
        .collect();
    PerceptionFrame::new(
        organism_id,
        tick,
        sensor_profile,
        sensory,
        BodySnapshot { pose: Pose { translation, ..Pose::IDENTITY }, velocity: Velocity::ZERO },
        HomeostaticSnapshot::baseline(tick),
        candidates,
        SensorProfileProvenance::new(sensor_profile, SensoryAbiVersion::CURRENT, tick).unwrap(),
        grounded_object_slots,
    )
    .unwrap()
}

#[cfg(feature = "gpu-tests")]
pub struct GpuTestBrain {
    pub backend: alife_gpu_backend::GpuClosedLoopBackend,
    pub handle: alife_gpu_backend::GpuBrainHandle,
    brain_phenotype: BrainPhenotype,
    physiology: alife_core::CreaturePhenotype,
}

#[cfg(feature = "gpu-tests")]
pub fn test_physiology(
    species_seed: u64,
    brain: &BrainPhenotype,
) -> Result<alife_core::CreaturePhenotype, alife_core::ScaffoldContractError> {
    let foundation = alife_core::FoundationGeneticIdentity::new(species_seed, 1, 1, brain.brain_class_id())?;
    alife_core::CreatureGenome::early_mammal_founder(species_seed, foundation)?.express()
}

#[cfg(feature = "gpu-tests")]
pub fn physiology_receptor_frame(
    physiology: &alife_core::CreaturePhenotype,
    source_tick: Tick,
) -> Result<alife_core::NeuralReceptorFrame, alife_core::ScaffoldContractError> {
    alife_core::BiochemistryState::new(physiology, source_tick)?.neural_receptor_frame(physiology)
}

#[cfg(feature = "gpu-tests")]
pub fn bind_chemistry_receptor_effects(
    upload: alife_gpu_backend::GpuMemoryContextUpload,
    brain: &BrainPhenotype,
    physiology: &alife_core::CreaturePhenotype,
    source_tick: Tick,
) -> Result<alife_gpu_backend::GpuMemoryContextUpload, alife_core::ScaffoldContractError> {
    let receptors = physiology_receptor_frame(physiology, source_tick)?;
    let expression = alife_core::NeuralReceptorPhenotype::compile(brain)?;
    let effects = alife_core::NeuralReceptorEffects::from_frame(&receptors, &expression)?;
    upload.bind_neural_receptor_effects(effects).map_err(|_| alife_core::ScaffoldContractError::InvalidPerceptionFrame)
}

#[cfg(feature = "gpu-tests")]
impl GpuTestBrain {
    pub fn brain_phenotype(&self) -> &BrainPhenotype {
        &self.brain_phenotype
    }

    pub fn physiology(&self) -> &alife_core::CreaturePhenotype {
        &self.physiology
    }

    pub fn from_phenotype(
        organism_id: OrganismId,
        phenotype: BrainPhenotype,
    ) -> Result<Self, alife_core::ScaffoldContractError> {
        let physiology = test_physiology(organism_id.raw(), &phenotype)?;
        let mut backend = alife_gpu_backend::GpuClosedLoopBackend::new_required(
            alife_gpu_backend::GpuRuntimeProfile::production_v1(),
        )?;
        let handle = backend.insert_brain(organism_id, phenotype.clone())?;
        Ok(Self { backend, handle, brain_phenotype: phenotype, physiology })
    }

    pub fn tick(
        &mut self,
        frame: &PerceptionFrame,
    ) -> Result<alife_gpu_backend::GpuClosedLoopTick, alife_core::ScaffoldContractError> {
        tick_with_receptors(&mut self.backend, self.handle, &self.brain_phenotype, &self.physiology, frame)
            .map(|(_, tick)| tick)
    }

    pub fn apply_sealed_outcome(
        &mut self,
        patch: &alife_core::ExperiencePatch,
    ) -> Result<alife_gpu_backend::GpuLearningReceipt, alife_core::ScaffoldContractError> {
        let receptors = physiology_receptor_frame(&self.physiology, patch.pre_action().tick)?;
        self.backend.apply_sealed_outcome(self.handle, patch, &receptors)
    }
}

pub fn two_head_n512_genome() -> BrainGenome {
    let genome = BrainGenome::scaffold(42, BrainCapacityClass::n512().id());
    let p = genome.cognitive_architecture();
    let architecture = alife_core::genome::CognitiveArchitectureGenomeParameters::try_new_v1(
        p.attention_capacity(),
        p.active_concept_limit(),
        p.active_gap_limit(),
        p.predictor_capacity(),
        p.predictor_learning_rate(),
        2,
        p.motor_head_width(),
        p.dendritic_branch_capacity(),
        p.structural_candidate_budget(),
        p.structural_edit_budget(),
        p.sleep_trigger_threshold(),
        p.sleep_replay_rate(),
        p.sleep_consolidation_rate(),
        p.attention_learning_rate(),
        p.concept_learning_rate(),
        p.motor_learning_rate(),
        p.structural_learning_rate(),
    )
    .unwrap();
    genome.with_cognitive_architecture(architecture).unwrap()
}
pub fn try_empty_recall(
    source: &PerceptionFrame,
) -> Result<(PerceptionFrame, alife_core::FinalizedMemoryRecall), alife_core::ScaffoldContractError> {
    let draft = alife_core::PerceptionFrameDraft::new(
        source.organism_id(),
        source.tick(),
        source.sensor_profile(),
        source.sensory().clone(),
        source.body(),
        *source.homeostasis(),
        source.candidates().to_vec(),
        source.profile_provenance(),
        source.grounded_object_slots().to_vec(),
    )?;
    let bank = alife_core::MemoryBank::new(alife_core::MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0)?)?)?;
    bank.recall_frame(&draft)?.finalize(draft)
}

pub fn empty_recall(source: &PerceptionFrame) -> (PerceptionFrame, alife_core::FinalizedMemoryRecall) {
    try_empty_recall(source).unwrap()
}

#[cfg(feature = "gpu-tests")]
pub fn tick_chemistry_batch(
    backend: &mut alife_gpu_backend::GpuClosedLoopBackend,
    rows: &[(alife_gpu_backend::GpuBrainHandle, &BrainPhenotype, &alife_core::CreaturePhenotype, &PerceptionFrame)],
) -> Result<Vec<(PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick)>, alife_core::ScaffoldContractError> {
    let mut frames = Vec::with_capacity(rows.len());
    let mut recalls = Vec::with_capacity(rows.len());
    for (handle, brain, _, source) in rows.iter().copied() {
        if handle.organism_id() != source.organism_id()
            || handle.class_id() != brain.brain_class_id()
            || handle.phenotype_hash() != brain.phenotype_hash()
        {
            return Err(alife_core::ScaffoldContractError::BrainOwnershipMismatch);
        }
        let (frame, recall) = try_empty_recall(source)?;
        frames.push(frame);
        recalls.push(recall);
    }

    let mut uploads = Vec::with_capacity(rows.len());
    for (index, (handle, brain, physiology, _)) in rows.iter().copied().enumerate() {
        let upload = backend.prepare_memory_context_upload(handle, &frames[index], &recalls[index])?;
        uploads.push(bind_chemistry_receptor_effects(upload, brain, physiology, frames[index].tick())?);
    }

    let inputs = rows
        .iter()
        .copied()
        .enumerate()
        .map(|(index, (handle, _, _, _))| {
            alife_gpu_backend::GpuClosedLoopMemoryTickInput::try_new(handle, &frames[index], &uploads[index])
        })
        .collect::<Result<Vec<_>, _>>()?;
    let batch = alife_gpu_backend::GpuClosedLoopMemoryBatchInput::try_new(inputs)?;
    let ticks = backend.tick_memory_batch(&batch)?;
    if frames.len() != ticks.len() {
        return Err(alife_core::ScaffoldContractError::InvalidDecisionEvidence);
    }
    Ok(frames.into_iter().zip(ticks).collect())
}

#[cfg(feature = "gpu-tests")]
pub fn tick_with_receptors(
    backend: &mut alife_gpu_backend::GpuClosedLoopBackend,
    handle: alife_gpu_backend::GpuBrainHandle,
    brain: &BrainPhenotype,
    physiology: &alife_core::CreaturePhenotype,
    source: &PerceptionFrame,
) -> Result<(PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick), alife_core::ScaffoldContractError> {
    tick_chemistry_batch(backend, &[(handle, brain, physiology, source)])?
        .into_iter()
        .next()
        .ok_or(alife_core::ScaffoldContractError::InvalidDecisionEvidence)
}

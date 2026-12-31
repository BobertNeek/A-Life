//! Shared GPU fixtures and bounded readback helpers.
#![allow(dead_code)] // Shared by integration targets that intentionally use disjoint helpers.

pub mod scaling;

use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, AlphaMask, BodySnapshot, BrainCapacityClass, BrainGenome,
    BrainPhenotype, CandidateActionFamily, CandidateFeatureVector, CandidateObservationRef, Confidence,
    DevelopmentState, DurationTicks, GroundedObjectSlotV1, HomeostaticSnapshot, NormalizedScalar, OrganismId,
    PerceptionFrame, PerceptionFrameDraft, PhenotypeCompiler, PlasticityGenomeParameters, Pose, SensorProfile,
    SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, Tick, TrackedObjectId, Vec3f,
    Velocity,
};

pub fn n512_phenotype(seed: u64) -> BrainPhenotype {
    phenotype_for_capacity_at_maturation(BrainCapacityClass::n512(), seed, 0.35, SensorProfile::PrivilegedAffordanceV1)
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

pub fn controlled_sensory_n512_phenotype() -> BrainPhenotype {
    // Seed 15 is the checked-in deterministic fixture with the required encoded two-hop sensory-to-motor path.
    n512_phenotype(15)
}

pub fn controlled_learning_fixture(modulator_sign: f32) -> (BrainGenome, DevelopmentState, BrainPhenotype) {
    let capacity = BrainCapacityClass::n512();
    let params =
        PlasticityGenomeParameters::try_new_v1(0.95, 1.0, 0.0, 0.25, modulator_sign, -2.0, 2.0, 0.5, 4.0, 0.5).unwrap();
    // Seed 42 is the deterministic procedural N512 fixture whose unmodified
    // production graph yields a nonzero candidate logit for the learning frame.
    let mut genome = BrainGenome::scaffold(42, capacity.id()).with_plasticity_parameters(params).unwrap();
    genome.alpha_mask = AlphaMask::default_for_projection(NormalizedScalar::new(1.0).unwrap());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let phenotype =
        PhenotypeCompiler::compile(&genome, &capacity, &development, SensorProfile::PrivilegedAffordanceV1).unwrap();
    (genome, development, phenotype)
}

pub fn controlled_learning_n512_phenotype(modulator_sign: f32) -> BrainPhenotype {
    controlled_learning_fixture(modulator_sign).2
}

pub fn object_slot(slot_index: u16, tracked_id: u64, bearing: [f32; 2]) -> GroundedObjectSlotV1 {
    GroundedObjectSlotV1 {
        slot_index,
        tracked_object_id: TrackedObjectId(tracked_id),
        bearing,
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
    }
}

pub fn make_candidate(
    index: u16,
    id: u32,
    action: (ActionKind, CandidateActionFamily),
    obs: CandidateObservationRef,
    target: ActionTarget,
    features: CandidateFeatureVector,
    (conf, effort, min_dur, max_dur): (f32, f32, u32, u32),
) -> ActionCandidate {
    ActionCandidate::new(
        index,
        ActionId(id),
        action.0,
        action.1,
        obs,
        target,
        features,
        Confidence::new(conf).unwrap(),
        NormalizedScalar::new(effort).unwrap(),
        DurationTicks::new(min_dur),
        DurationTicks::new(max_dur),
    )
    .unwrap()
}

pub fn perception_frame_for_profile_at_tick(
    organism_raw: u64,
    tick_raw: u64,
    sensor_profile: SensorProfile,
    nonzero: bool,
    candidate_count: usize,
) -> PerceptionFrame {
    assert!((1..=2).contains(&candidate_count));
    let (organism_id, tick) = (OrganismId(organism_raw), Tick::new(tick_raw));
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
    // Inspect needs an observed slot even on terrain profiles without dedicated object ports.
    let grounded_object_slots =
        if sensor_profile == SensorProfile::GroundedObjectSlotsV1 || sensor_profile.has_terrain_vision() {
            (0..candidate_count)
                .map(|i| {
                    let bearing = if nonzero { [0.5 + i as f32 * 0.1, 0.0] } else { [0.0; 2] };
                    object_slot(i as u16, organism_raw * 16 + i as u64 + 1, bearing)
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
    let candidates = (0..candidate_count)
        .map(|i| {
            let (obs, features) = if let Some(slot) = grounded_object_slots.get(i) {
                (CandidateObservationRef::ObjectSlot(slot.slot_index), slot.candidate_features().unwrap())
            } else {
                let mut features = CandidateFeatureVector::zero();
                if nonzero {
                    features.0[i] = 0.5 + i as f32 * 0.1;
                }
                (CandidateObservationRef::None, features)
            };
            make_candidate(
                i as u16,
                4 + i as u32,
                (ActionKind::Inspect, CandidateActionFamily::Inspect),
                obs,
                ActionTarget::NONE,
                features,
                (0.8, 0.1, 1, 1),
            )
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

pub fn draft_from_frame(source: &PerceptionFrame) -> Result<PerceptionFrameDraft, alife_core::ContractError> {
    PerceptionFrameDraft::new(
        source.organism_id(),
        source.tick(),
        source.sensor_profile(),
        source.sensory().clone(),
        source.body(),
        *source.homeostasis(),
        source.candidates().to_vec(),
        source.profile_provenance(),
        source.grounded_object_slots().to_vec(),
    )
}

#[cfg(feature = "gpu-tests")]
pub fn test_physiology(
    species_seed: u64,
    brain: &BrainPhenotype,
) -> Result<alife_core::CreaturePhenotype, alife_core::ContractError> {
    let foundation = alife_core::FoundationGeneticIdentity::new(species_seed, 1, 1, brain.brain_class_id())?;
    alife_core::CreatureGenome::early_mammal_founder(species_seed, foundation)?.express()
}

#[cfg(feature = "gpu-tests")]
pub fn bind_chemistry_receptor_effects(
    upload: alife_gpu_backend::GpuMemoryContextUpload,
    brain: &BrainPhenotype,
    physiology: &alife_core::CreaturePhenotype,
    source_tick: Tick,
) -> Result<alife_gpu_backend::GpuMemoryContextUpload, alife_core::ContractError> {
    let receptors = alife_core::BiochemistryState::new(physiology, source_tick)?.neural_receptor_frame(physiology)?;
    let expression = alife_core::NeuralReceptorPhenotype::compile(brain)?;
    let effects = alife_core::NeuralReceptorEffects::from_frame(&receptors, &expression)?;
    upload.bind_neural_receptor_effects(effects).map_err(|_| alife_core::ContractError::InvalidPerceptionFrame)
}

pub fn try_empty_recall(
    source: &PerceptionFrame,
) -> Result<(PerceptionFrame, alife_core::FinalizedMemoryRecall), alife_core::ContractError> {
    let draft = draft_from_frame(source)?;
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
) -> Result<Vec<(PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick)>, alife_core::ContractError> {
    let mut recalled = Vec::with_capacity(rows.len());
    for &(handle, brain, _, source) in rows {
        if handle.organism_id() != source.organism_id()
            || handle.class_id() != brain.brain_class_id()
            || handle.phenotype_hash() != brain.phenotype_hash()
        {
            return Err(alife_core::ContractError::BrainOwnershipMismatch);
        }
        recalled.push(try_empty_recall(source)?);
    }
    let uploads = rows
        .iter()
        .zip(&recalled)
        .map(|(&(handle, brain, physiology, _), (frame, recall))| {
            let upload = backend.prepare_memory_context_upload(handle, frame, recall)?;
            bind_chemistry_receptor_effects(upload, brain, physiology, frame.tick())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let inputs = rows
        .iter()
        .enumerate()
        .map(|(i, &(handle, _, _, _))| {
            alife_gpu_backend::GpuClosedLoopMemoryTickInput::try_new(handle, &recalled[i].0, &uploads[i])
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ticks = backend.tick_memory_batch(&alife_gpu_backend::GpuClosedLoopMemoryBatchInput::try_new(inputs)?)?;
    if recalled.len() != ticks.len() {
        return Err(alife_core::ContractError::InvalidDecisionEvidence);
    }
    Ok(recalled.into_iter().map(|(frame, _)| frame).zip(ticks).collect())
}

#[cfg(feature = "gpu-tests")]
pub fn tick_with_receptors(
    backend: &mut alife_gpu_backend::GpuClosedLoopBackend,
    handle: alife_gpu_backend::GpuBrainHandle,
    brain: &BrainPhenotype,
    physiology: &alife_core::CreaturePhenotype,
    source: &PerceptionFrame,
) -> Result<(PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick), alife_core::ContractError> {
    tick_chemistry_batch(backend, &[(handle, brain, physiology, source)])?
        .into_iter()
        .next()
        .ok_or(alife_core::ContractError::InvalidDecisionEvidence)
}

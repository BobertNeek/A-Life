//! Shared GPU fixtures and bounded readback helpers.
#![allow(dead_code)] // Shared by integration targets that intentionally use disjoint helpers.

pub mod scaling;
#[cfg(all(feature = "gpu-tests", feature = "training-rollout"))]
pub mod visible_object_parity;

use alife_core::{
    ActionCandidate, ActionId, ActionKind, ActionTarget, AlphaMask, BodySnapshot,
    BrainCapacityClass, BrainGenome, BrainPhenotype, CandidateActionFamily, CandidateFeatureVector,
    CandidateObservationRef, Confidence, DevelopmentState, DurationTicks, GroundedObjectSlotV1,
    HomeostaticSnapshot, LobeKind, NormalizedScalar, OrganismId, PerceptionFrame,
    PhenotypeCompiler, PlasticityGenomeParameters, Pose, SensorChannelGene, SensorChannelKind,
    SensorProfile, SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot,
    Tick, TrackedObjectId, Vec3f, Velocity,
};

pub fn n512_phenotype(seed: u64) -> BrainPhenotype {
    n512_phenotype_at_maturation(seed, 0.35)
}

pub fn n512_phenotype_at_maturation(seed: u64, maturation: f32) -> BrainPhenotype {
    n512_phenotype_for_profile_at_maturation(
        seed,
        maturation,
        SensorProfile::PrivilegedAffordanceV1,
    )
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
    let development = DevelopmentState::new(
        genome.id,
        Tick::ZERO,
        NormalizedScalar::new(maturation).unwrap(),
    );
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
    let parameters = PlasticityGenomeParameters::try_new_v1(
        0.95,
        1.0,
        0.0,
        0.25,
        modulator_sign,
        -2.0,
        2.0,
        0.5,
        4.0,
        0.5,
    )
    .unwrap();
    // Seed 42 is the deterministic procedural N512 fixture whose unmodified
    // production graph yields a nonzero candidate logit for the learning frame.
    let mut genome = BrainGenome::scaffold(42, capacity.id())
        .with_plasticity_parameters(parameters)
        .unwrap();
    genome.alpha_mask = AlphaMask::default_for_projection(NormalizedScalar::new(1.0).unwrap());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::PrivilegedAffordanceV1,
    )
    .unwrap()
}

pub fn heterogeneous_n512_phenotypes() -> [BrainPhenotype; 2] {
    let capacity = BrainCapacityClass::n512();
    let baseline_genome = BrainGenome::scaffold(9, capacity.id());
    let development = DevelopmentState::new(
        baseline_genome.id,
        Tick::ZERO,
        NormalizedScalar::new(0.35).unwrap(),
    );
    let baseline = PhenotypeCompiler::compile(
        &baseline_genome,
        &capacity,
        &development,
        SensorProfile::PrivilegedAffordanceV1,
    )
    .unwrap();

    let mut changed_genome = baseline_genome;
    changed_genome.sparse_density_priors[0].density = NormalizedScalar::new(0.08).unwrap();
    changed_genome
        .sensor_layout
        .channels
        .push(SensorChannelGene {
            kind: SensorChannelKind::Hearing,
            receptor_count: 8,
            target_lobe: LobeKind::SocialCommunication,
            enabled_at_maturation: 0,
        });
    let changed = PhenotypeCompiler::compile(
        &changed_genome,
        &capacity,
        &development,
        SensorProfile::PrivilegedAffordanceV1,
    )
    .unwrap();

    assert_ne!(baseline.phenotype_hash(), changed.phenotype_hash());
    assert_ne!(
        baseline.sensor_encoder().assignments(),
        changed.sensor_encoder().assignments()
    );
    assert_ne!(
        baseline
            .projections()
            .iter()
            .map(|projection| projection.synapse_range())
            .collect::<Vec<_>>(),
        changed
            .projections()
            .iter()
            .map(|projection| projection.synapse_range())
            .collect::<Vec<_>>()
    );
    assert_ne!(baseline.candidate_decoder(), changed.candidate_decoder());
    [baseline, changed]
}

pub fn perception_frame(
    organism_raw: u64,
    nonzero: bool,
    candidate_count: usize,
) -> PerceptionFrame {
    perception_frame_for_profile(
        organism_raw,
        SensorProfile::PrivilegedAffordanceV1,
        nonzero,
        candidate_count,
    )
}

pub fn perception_frame_for_profile(
    organism_raw: u64,
    sensor_profile: SensorProfile,
    nonzero: bool,
    candidate_count: usize,
) -> PerceptionFrame {
    perception_frame_for_profile_at_tick(
        organism_raw,
        77 + organism_raw,
        sensor_profile,
        nonzero,
        candidate_count,
    )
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
    let sensory =
        SensorySnapshot::new(organism_id, tick, Vec3f::ZERO, channels, Default::default()).unwrap();
    let grounded_object_slots = if matches!(
        sensor_profile,
        SensorProfile::GroundedObjectSlotsV1 | SensorProfile::GroundedTerrainObjectPortsV2
    ) {
        (0..candidate_count)
            .map(|index| GroundedObjectSlotV1 {
                slot_index: index as u16,
                tracked_object_id: TrackedObjectId(organism_raw * 16 + index as u64 + 1),
                bearing: if nonzero {
                    [0.5 + index as f32 * 0.1, 0.0]
                } else {
                    [0.0; 2]
                },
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
                    SensorProfile::GroundedObjectSlotsV1
                        | SensorProfile::GroundedTerrainObjectPortsV2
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
        BodySnapshot {
            pose: Pose {
                translation,
                ..Pose::IDENTITY
            },
            velocity: Velocity::ZERO,
        },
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
    let foundation =
        alife_core::FoundationGeneticIdentity::new(species_seed, 1, 1, brain.brain_class_id())?;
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
    upload
        .bind_neural_receptor_effects(effects)
        .map_err(|_| alife_core::ScaffoldContractError::InvalidPerceptionFrame)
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
        Ok(Self {
            backend,
            handle,
            brain_phenotype: phenotype,
            physiology,
        })
    }

    pub fn tick(
        &mut self,
        frame: &PerceptionFrame,
    ) -> Result<alife_gpu_backend::GpuClosedLoopTick, alife_core::ScaffoldContractError> {
        tick_with_receptors(
            &mut self.backend,
            self.handle,
            &self.brain_phenotype,
            &self.physiology,
            frame,
        )
        .map(|(_, tick)| tick)
    }

    pub fn apply_sealed_outcome(
        &mut self,
        patch: &alife_core::ExperiencePatch,
    ) -> Result<alife_gpu_backend::GpuLearningReceipt, alife_core::ScaffoldContractError> {
        let receptors = physiology_receptor_frame(&self.physiology, patch.pre_action().tick)?;
        self.backend
            .apply_sealed_outcome(self.handle, patch, &receptors)
    }
}

#[cfg(feature = "gpu-tests")]
mod hardware {
    use std::sync::mpsc;

    use alife_core::{
        BrainActivityPolicyV1, BrainCapacityClass, BrainDispatchIdentity, BrainPhenotype,
        FinalizedMemoryRecall, GpuPressureSample, GpuPressureSampleInput, LobeKind,
        NeuralThrottleDecision, PerceptionFrame,
    };
    use alife_gpu_backend::{
        GpuActiveBatchEntry, GpuBrainSlot, GpuClassBucketBuffers, GpuClassBucketPlan,
        GpuClosedLoopPipelines, GpuMemoryContextDispatchReceipt, GpuMemoryContextUpload,
        GpuPerceptionUpload, GpuPhenotypeUpload, GpuSelectionRecord,
    };

    const SLOT_COUNT: usize = 3;
    const MAX_SAMPLE_WORDS_PER_BANK: usize = 8;
    const DIAGNOSTIC_WORDS: usize = 4;
    const WORDS_PER_SLOT: usize = MAX_SAMPLE_WORDS_PER_BANK * 2 + DIAGNOSTIC_WORDS;
    const READBACK_WORDS: usize = SLOT_COUNT * WORDS_PER_SLOT;
    const FRAME_BASE_WORDS: u32 = 64;
    const MUTABLE_GUARD_WORDS: usize = 16;
    const MUTABLE_GUARD_PATTERN: u32 = 0xa5a5_5a5a;

    #[derive(Debug, Clone, PartialEq)]
    pub struct SlotReadback {
        pub activation_a: Vec<f32>,
        pub activation_b: Vec<f32>,
        pub active_tiles: u32,
        pub active_synapses: u32,
        pub finite_rejections: u32,
        pub gpu_active_side: u32,
    }

    #[derive(Debug, Clone)]
    pub struct BatchReadback {
        pub adapter_name: String,
        pub slots: Vec<SlotReadback>,
        pub host_final_sides: Vec<u32>,
        pub sample_indices: Vec<u32>,
        pub recurrent_sample_positions: Vec<usize>,
        pub loop_sample_positions: Vec<usize>,
        pub readback_bytes: u64,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct CompactSelection {
        pub candidate_index: u32,
        pub logit: f32,
        pub confidence_q16: u32,
        pub status: u32,
        pub dispatch_generation: u64,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct GpuFrameResult {
        pub adapter_identity: String,
        pub selection: CompactSelection,
        pub record: GpuSelectionRecord,
        pub active_activation_side: u32,
        pub compact_readback_bytes: u64,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct GpuPendingFrameResult {
        pub result: GpuFrameResult,
        pub pending: alife_gpu_backend::GpuPendingEligibilityRecord,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DecoderLesionReceipt {
        pub adapter_identity: String,
        pub changed_ranges: Vec<std::ops::Range<u32>>,
    }

    pub struct GpuPipelineFixture {
        adapter_name: String,
        device: wgpu::Device,
        queue: wgpu::Queue,
        buffers: GpuClassBucketBuffers,
        manual_readback: wgpu::Buffer,
        pipelines: GpuClosedLoopPipelines,
        plan: GpuClassBucketPlan,
        slots: [GpuBrainSlot; SLOT_COUNT],
        phenotypes: [BrainPhenotype; SLOT_COUNT],
        immutable_weight_words: Vec<u32>,
        initial_mutable_state_words: Vec<u32>,
        transaction_generations: [u64; SLOT_COUNT],
        sample_indices: Vec<u32>,
        recurrent_sample_positions: Vec<usize>,
        loop_sample_positions: Vec<usize>,
    }

    #[allow(clippy::too_many_arguments)]
    fn activity_decision_for(
        phenotype: &BrainPhenotype,
        slot: &GpuBrainSlot,
        frame: &PerceptionFrame,
        dispatch_generation: u64,
        completed_gpu_time_ns: u64,
        queue_depth: u32,
        logical_heap_pressure_q16: u32,
        brain_atp_fraction_q16: u32,
    ) -> NeuralThrottleDecision {
        let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id()).unwrap();
        let policy = BrainActivityPolicyV1::production_v1();
        let identity = BrainDispatchIdentity {
            organism_id_raw: frame.organism_id().raw(),
            tick: frame.tick().0,
            class_id_raw: phenotype.brain_class_id().raw(),
            handle_slot: slot.record().slot,
            handle_generation: slot.record().slot_generation,
            sequence_cursor: dispatch_generation,
            dispatch_generation,
            frame_digest: frame.frame_digest().0,
        };
        let pressure = GpuPressureSample::try_new(
            &policy,
            GpuPressureSampleInput {
                identity,
                source_dispatch_generation: dispatch_generation.saturating_sub(1),
                source_frame_digest: if dispatch_generation == 1 {
                    [0; 4]
                } else {
                    frame.frame_digest().0
                },
                completed_gpu_time_ns,
                queue_depth,
                logical_heap_used: u64::from(logical_heap_pressure_q16),
                logical_heap_capacity: 65_535,
                brain_atp_remaining_q16: brain_atp_fraction_q16,
                brain_atp_capacity_q16: 65_535,
            },
        )
        .unwrap();
        NeuralThrottleDecision::derive(&policy, phenotype, capacity.execution(), identity, pressure)
            .unwrap()
    }

    impl GpuPipelineFixture {
        pub async fn new(phenotype: &BrainPhenotype) -> Self {
            Self::new_with_phenotypes([phenotype, phenotype, phenotype]).await
        }

        pub async fn new_with_phenotypes(phenotypes: [&BrainPhenotype; SLOT_COUNT]) -> Self {
            assert!(phenotypes
                .iter()
                .all(|phenotype| phenotype.brain_class_id() == BrainCapacityClass::N512_ID));
            let capacity = BrainCapacityClass::n512();
            let mut plan = GpuClassBucketPlan::new(capacity, SLOT_COUNT as u32).unwrap();
            let slot0 = plan.insert_phenotype(0, 7, phenotypes[0]).unwrap();
            let slot1 = plan.insert_phenotype(1, 7, phenotypes[1]).unwrap();
            let slot2 = plan.insert_phenotype(2, 7, phenotypes[2]).unwrap();

            let instance = wgpu::Instance::default();
            let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
            let inventory = adapters
                .iter()
                .map(|adapter| format!("{:?}", adapter.get_info()))
                .collect::<Vec<_>>()
                .join("\n");
            let adapter = adapters
                .into_iter()
                .find(|adapter| {
                    matches!(
                        adapter.get_info().device_type,
                        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
                    )
                })
                .unwrap_or_else(|| {
                    panic!("no integrated/discrete GPU adapter; inventory:\n{inventory}")
                });
            let info = adapter.get_info();
            preflight_n512_limits(&adapter, &capacity);
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("closed-loop-wgsl-test-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    trace: wgpu::Trace::Off,
                })
                .await
                .expect("gpu-tests requires the selected GPU device");

            let immutable_weight_words = plan.immutable_weight_words().to_vec();
            let upload = GpuPhenotypeUpload::try_from(phenotypes[0]).unwrap();
            let (sample_indices, recurrent_sample_positions, loop_sample_positions) =
                derive_sample_indices(&upload, phenotypes[0].neuron_count());
            let mut initial_mutable_state_words = plan.mutable_state_words().to_vec();
            for slot in [&slot0, &slot1, &slot2] {
                let a = 0.125_f32.to_bits();
                let b = (-0.25_f32).to_bits();
                initial_mutable_state_words[slot.word_ranges().activation_a_words.start as usize
                    ..slot.word_ranges().activation_a_words.end as usize]
                    .fill(a);
                initial_mutable_state_words[slot.word_ranges().activation_b_words.start as usize
                    ..slot.word_ranges().activation_b_words.end as usize]
                    .fill(b);
            }
            initial_mutable_state_words.extend(std::iter::repeat_n(
                MUTABLE_GUARD_PATTERN,
                MUTABLE_GUARD_WORDS,
            ));
            let manual_readback = empty_buffer(
                &device,
                "bounded-manual-neural-readback",
                (READBACK_WORDS * 4) as u64,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );
            let buffers = GpuClassBucketBuffers::new(
                &plan,
                initialized_storage(
                    &device,
                    "brain-slots",
                    bytemuck::cast_slice(plan.brain_slot_records()),
                    true,
                ),
                initialized_storage(
                    &device,
                    "identities",
                    bytemuck::cast_slice(plan.phenotype_identities()),
                    false,
                ),
                initialized_storage(
                    &device,
                    "immutable-plan",
                    bytemuck::cast_slice(plan.immutable_plan_words()),
                    false,
                ),
                initialized_storage(
                    &device,
                    "immutable-weights",
                    bytemuck::cast_slice(plan.immutable_weight_words()),
                    true,
                ),
                empty_storage(
                    &device,
                    "dispatch-rows",
                    (SLOT_COUNT * alife_gpu_backend::GPU_ACTIVE_DISPATCH_ROW_WORDS * 4) as u64,
                    false,
                ),
                empty_storage(&device, "frame-payload", 4096, false),
                initialized_storage(
                    &device,
                    "mutable-state",
                    bytemuck::cast_slice(&initial_mutable_state_words),
                    true,
                ),
                empty_buffer(
                    &device,
                    "upload-staging",
                    4096,
                    wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                ),
                empty_buffer(
                    &device,
                    "compact-readback",
                    (SLOT_COUNT * alife_gpu_backend::GPU_CLOSED_LOOP_TICK_READBACK_BYTES) as u64,
                    wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                ),
            )
            .unwrap();
            let pipelines = GpuClosedLoopPipelines::new(&device, &buffers).unwrap();
            let mut fixture = Self {
                adapter_name: format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type),
                device,
                queue,
                buffers,
                manual_readback,
                pipelines,
                plan,
                slots: [slot0, slot1, slot2],
                phenotypes: [
                    phenotypes[0].clone(),
                    phenotypes[1].clone(),
                    phenotypes[2].clone(),
                ],
                immutable_weight_words,
                initial_mutable_state_words,
                transaction_generations: [1; SLOT_COUNT],
                sample_indices,
                recurrent_sample_positions,
                loop_sample_positions,
            };
            fixture.restore_mutable_checkpoint();
            fixture
        }

        pub fn restore_mutable_checkpoint(&mut self) {
            self.pipelines
                .reset_active_sides_for_hardware_diagnostic()
                .unwrap();
            let mutable = self.buffers.neural_buffers()[6];
            self.queue.write_buffer(
                mutable,
                0,
                bytemuck::cast_slice(&self.initial_mutable_state_words),
            );
            self.transaction_generations = [1; SLOT_COUNT];
        }

        pub fn set_recurrent_genetic_weights_zeroed(&self, zeroed: bool) {
            let weights = self.buffers.neural_buffers()[3];
            for slot in &self.slots {
                let start = slot.word_ranges().genetic_weight_words.start as usize;
                let count = slot.record().recurrent_synapse_count as usize;
                let words = if zeroed {
                    vec![0_u32; count]
                } else {
                    self.immutable_weight_words[start..start + count].to_vec()
                };
                self.queue
                    .write_buffer(weights, start as u64 * 4, bytemuck::cast_slice(&words));
            }
        }

        pub fn set_decoder_genetic_weights_zeroed(&self, zeroed: bool) {
            let weights = self.buffers.neural_buffers()[3];
            for slot in &self.slots {
                let start = slot.word_ranges().genetic_weight_words.start as usize
                    + slot.record().recurrent_synapse_count as usize;
                let end = slot.word_ranges().genetic_weight_words.end as usize;
                let words = if zeroed {
                    vec![0_u32; end - start]
                } else {
                    self.immutable_weight_words[start..end].to_vec()
                };
                self.queue
                    .write_buffer(weights, start as u64 * 4, bytemuck::cast_slice(&words));
            }
        }

        pub fn set_genetic_weight_for_slot(
            &self,
            slot_index: usize,
            global_synapse_id: u32,
            value: f32,
        ) {
            assert!(slot_index < SLOT_COUNT);
            assert!(value.is_finite());
            let slot = &self.slots[slot_index];
            assert!(global_synapse_id < slot.record().synapse_count);
            let word = slot.word_ranges().genetic_weight_words.start + global_synapse_id;
            self.queue.write_buffer(
                self.buffers.neural_buffers()[3],
                u64::from(word) * 4,
                bytemuck::bytes_of(&value.to_bits()),
            );
        }

        pub fn lesion_decoder_genetic_weights(&self) -> DecoderLesionReceipt {
            let mut changed_ranges = Vec::with_capacity(SLOT_COUNT);
            for slot in &self.slots {
                let start = slot.word_ranges().genetic_weight_words.start
                    + slot.record().recurrent_synapse_count;
                let end = slot.word_ranges().genetic_weight_words.end;
                assert!(self.immutable_weight_words[start as usize..end as usize]
                    .iter()
                    .any(|word| *word != 0));
                changed_ranges.push(start..end);
            }
            self.set_decoder_genetic_weights_zeroed(true);
            DecoderLesionReceipt {
                adapter_identity: self.adapter_name.clone(),
                changed_ranges,
            }
        }

        pub fn set_all_genetic_weights_zeroed(&self, zeroed: bool) {
            let weights = self.buffers.neural_buffers()[3];
            let words = if zeroed {
                vec![0_u32; self.immutable_weight_words.len()]
            } else {
                self.immutable_weight_words.clone()
            };
            self.queue
                .write_buffer(weights, 0, bytemuck::cast_slice(&words));
        }

        pub fn set_decoder_genetic_weights_non_finite(&self) {
            let weights = self.buffers.neural_buffers()[3];
            for slot in &self.slots {
                let start = slot.word_ranges().genetic_weight_words.start as usize
                    + slot.record().recurrent_synapse_count as usize;
                let end = slot.word_ranges().genetic_weight_words.end as usize;
                let words = vec![f32::NAN.to_bits(); end - start];
                self.queue
                    .write_buffer(weights, start as u64 * 4, bytemuck::cast_slice(&words));
            }
        }

        pub fn zero_all_mutable_layers_and_assert_biases(&self, phenotype: &BrainPhenotype) {
            let upload = GpuPhenotypeUpload::try_from(phenotype).unwrap();
            let motor = phenotype
                .lobe_layout()
                .region(alife_core::LobeKind::ActionPlanning)
                .expect("test phenotype must contain the motor lobe");
            assert!(upload
                .neuron_dynamics
                .iter()
                .enumerate()
                .all(|(index, row)| {
                    let expected = if motor.contains_neuron(index as u32) {
                        0.05_f32
                    } else {
                        0.0_f32
                    };
                    row.bias_bits == expected.to_bits()
                }));
            assert!(upload
                .decoder_families
                .iter()
                .all(|row| row.bias_bits == 0.0_f32.to_bits()));
            let mut zero = self.initial_mutable_state_words.clone();
            for slot in &self.slots {
                for range in [
                    &slot.word_ranges().activation_a_words,
                    &slot.word_ranges().activation_b_words,
                    &slot.word_ranges().accumulator_words,
                    &slot.word_ranges().homeostasis_words,
                    &slot.word_ranges().lifetime_weight_words,
                    &slot.word_ranges().fast_weight_words,
                    &slot.word_ranges().recurrent_eligibility_words,
                    &slot.word_ranges().decoder_eligibility_words,
                    &slot.word_ranges().lifetime_weight_bank_1_words,
                    &slot.word_ranges().fast_weight_bank_1_words,
                    &slot.word_ranges().recurrent_eligibility_bank_1_words,
                    &slot.word_ranges().decoder_eligibility_bank_1_words,
                    &slot.word_ranges().encoded_input_words,
                    &slot.word_ranges().candidate_logit_words,
                    &slot.word_ranges().diagnostic_words,
                    &slot.word_ranges().selection_words,
                    &slot.word_ranges().pending_eligibility_words,
                    &slot.word_ranges().replay_event_words,
                    &slot.word_ranges().replay_sample_words,
                ] {
                    zero[range.start as usize..range.end as usize].fill(0);
                }
            }
            self.queue.write_buffer(
                self.buffers.neural_buffers()[6],
                0,
                bytemuck::cast_slice(&zero),
            );
        }

        pub fn configure_controlled_motor_loop_and_decoder(
            &self,
            phenotype: &BrainPhenotype,
            inspect_on_positive: bool,
        ) -> u32 {
            self.set_recurrent_genetic_weights_zeroed(true);
            self.set_decoder_genetic_weights_zeroed(true);
            let upload = GpuPhenotypeUpload::try_from(phenotype).unwrap();
            let decoder = upload.decoder_plans[0];
            let weights = self.buffers.neural_buffers()[3];
            let controlled = [0_u32, 2_u32]
                .into_iter()
                .find_map(|family_raw| {
                    let family = &upload.decoder_families[family_raw as usize];
                    assert_eq!(family.family_raw, family_raw);
                    let begin = ((family.weight_index_start
                        - upload.decoder_weight_index_word_base)
                        / 4) as usize;
                    let end = begin + family.weight_index_count as usize;
                    upload.decoder_weight_indices[begin..end]
                        .iter()
                        .filter(|map| map.input_lane == 0)
                        .find_map(|map| {
                            let target = decoder.motor_start + map.motor_index;
                            let recurrent_begin = upload.target_offsets[target as usize] as usize;
                            let recurrent_end = upload.target_offsets[target as usize + 1] as usize;
                            (recurrent_begin..recurrent_end)
                                .find(|cursor| upload.source_indices[*cursor] == target)
                                .map(|cursor| (family_raw, *map, target, cursor))
                        })
                })
                .expect("Idle or Inspect lane-zero motor has a recurrent self-loop");
            let (family_raw, map, target, self_cursor) = controlled;
            let dynamics = upload.neuron_dynamics[target as usize];
            assert_eq!(dynamics.bias_bits, 0.05_f32.to_bits());
            assert_eq!(dynamics.leak_bits, 0.25_f32.to_bits());
            assert_eq!(dynamics.activation_raw, 2);
            let recurrent_weight = -8.0_f32;
            let positive_winner_sign = if family_raw == 0 { 1.0_f32 } else { -1.0_f32 };
            let family_weight: f32 = if inspect_on_positive {
                -positive_winner_sign
            } else {
                positive_winner_sign
            };
            for slot in &self.slots {
                let recurrent_word =
                    slot.word_ranges().genetic_weight_words.start + self_cursor as u32;
                self.queue.write_buffer(
                    weights,
                    u64::from(recurrent_word) * 4,
                    bytemuck::bytes_of(&recurrent_weight.to_bits()),
                );
                let decoder_word =
                    slot.word_ranges().genetic_weight_words.start + map.global_synapse_id;
                self.queue.write_buffer(
                    weights,
                    u64::from(decoder_word) * 4,
                    bytemuck::bytes_of(&family_weight.to_bits()),
                );
            }
            let mutable = self.buffers.neural_buffers()[6];
            for slot in &self.slots {
                let positive = 1.0_f32;
                self.queue.write_buffer(
                    mutable,
                    u64::from(slot.word_ranges().activation_a_words.start + target) * 4,
                    bytemuck::bytes_of(&positive),
                );
                self.queue.write_buffer(
                    mutable,
                    u64::from(slot.word_ranges().activation_b_words.start + target) * 4,
                    bytemuck::bytes_of(&positive),
                );
            }
            map.global_synapse_id
        }

        pub fn configure_controlled_fast_bank_decoder(
            &self,
            phenotype: &BrainPhenotype,
            bank_0_value: f32,
            bank_1_value: f32,
        ) -> u32 {
            assert!(bank_0_value.is_finite());
            assert!(bank_1_value.is_finite());
            let global_synapse_id =
                self.configure_controlled_motor_loop_and_decoder(phenotype, true);
            self.set_decoder_genetic_weights_zeroed(true);
            let mutable = self.buffers.neural_buffers()[6];
            for slot in &self.slots {
                let alpha_word = slot.word_ranges().alpha_words.start + global_synapse_id;
                assert_ne!(
                    self.immutable_weight_words[alpha_word as usize],
                    0.0_f32.to_bits()
                );
                for (range, value) in [
                    (&slot.word_ranges().fast_weight_words, bank_0_value),
                    (&slot.word_ranges().fast_weight_bank_1_words, bank_1_value),
                ] {
                    self.queue.write_buffer(
                        mutable,
                        u64::from(range.start + global_synapse_id) * 4,
                        bytemuck::bytes_of(&value.to_bits()),
                    );
                }
            }
            global_synapse_id
        }

        pub fn set_active_weight_bank(&self, slot_index: usize, bank: u32) {
            assert!(slot_index < SLOT_COUNT);
            assert!(bank <= 1);
            let state_offset = self.slots[slot_index]
                .word_ranges()
                .learning_state_words
                .start;
            self.queue.write_buffer(
                self.buffers.neural_buffers()[6],
                u64::from(state_offset + 1) * 4,
                bytemuck::bytes_of(&bank),
            );
        }

        pub async fn read_fast_bank_pair(
            &self,
            slot_index: usize,
            global_synapse_id: u32,
        ) -> [u32; 2] {
            assert!(slot_index < SLOT_COUNT);
            let slot = &self.slots[slot_index];
            assert!(global_synapse_id < slot.record().synapse_count);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("closed-loop-fast-bank-selector-readback"),
                });
            for (destination, range) in [
                &slot.word_ranges().fast_weight_words,
                &slot.word_ranges().fast_weight_bank_1_words,
            ]
            .into_iter()
            .enumerate()
            {
                encoder.copy_buffer_to_buffer(
                    self.buffers.neural_buffers()[6],
                    u64::from(range.start + global_synapse_id) * 4,
                    &self.manual_readback,
                    destination as u64 * 4,
                    4,
                );
            }
            self.queue.submit(Some(encoder.finish()));
            let words = map_words(&self.device, &self.manual_readback, 2).await;
            [words[0], words[1]]
        }

        pub fn configure_controlled_sensory_path_and_decoder(&self, phenotype: &BrainPhenotype) {
            self.set_recurrent_genetic_weights_zeroed(true);
            self.set_decoder_genetic_weights_zeroed(true);
            self.zero_all_mutable_layers_and_assert_biases(phenotype);
            let upload = GpuPhenotypeUpload::try_from(phenotype).unwrap();
            let decoder = upload.decoder_plans[0];
            let sensory_targets = upload
                .encoder_assignments
                .iter()
                .filter(|row| row.source_group_raw == 1 && row.source_index == 0)
                .map(|row| row.target_neuron)
                .collect::<Vec<_>>();
            assert!(!sensory_targets.is_empty());
            let path = [0_u32, 2_u32]
                .into_iter()
                .find_map(|family_raw| {
                    let family = &upload.decoder_families[family_raw as usize];
                    let map_begin = ((family.weight_index_start
                        - upload.decoder_weight_index_word_base)
                        / 4) as usize;
                    let map_end = map_begin + family.weight_index_count as usize;
                    upload.decoder_weight_indices[map_begin..map_end]
                        .iter()
                        .filter(|map| map.input_lane == 0)
                        .find_map(|map| {
                            let motor = decoder.motor_start + map.motor_index;
                            let motor_begin = upload.target_offsets[motor as usize] as usize;
                            let motor_end = upload.target_offsets[motor as usize + 1] as usize;
                            (motor_begin..motor_end).find_map(|association_to_motor| {
                                let association = upload.source_indices[association_to_motor];
                                let association_begin =
                                    upload.target_offsets[association as usize] as usize;
                                let association_end =
                                    upload.target_offsets[association as usize + 1] as usize;
                                (association_begin..association_end)
                                    .find(|sensory_to_association| {
                                        sensory_targets.contains(
                                            &upload.source_indices[*sensory_to_association],
                                        )
                                    })
                                    .map(|sensory_to_association| {
                                        (*map, sensory_to_association, association_to_motor)
                                    })
                            })
                        })
                })
                .expect("compiled encoder and recurrent CSR expose a two-hop sensory-motor path");
            let (map, sensory_to_association, association_to_motor) = path;
            let weights = self.buffers.neural_buffers()[3];
            for slot in &self.slots {
                for cursor in [sensory_to_association, association_to_motor] {
                    let word = slot.word_ranges().genetic_weight_words.start + cursor as u32;
                    self.queue.write_buffer(
                        weights,
                        u64::from(word) * 4,
                        bytemuck::bytes_of(&4.0_f32.to_bits()),
                    );
                }
                let decoder_word =
                    slot.word_ranges().genetic_weight_words.start + map.global_synapse_id;
                self.queue.write_buffer(
                    weights,
                    u64::from(decoder_word) * 4,
                    bytemuck::bytes_of(&2.0_f32.to_bits()),
                );
            }
        }

        pub fn adapter_identity(&self) -> &str {
            &self.adapter_name
        }

        pub async fn run_frame(&mut self, frame: &PerceptionFrame) -> GpuFrameResult {
            let pending = self.run_slot_keep_pending(0, frame).await;
            if pending.result.record.status == 1 {
                self.discard_pending_for_slot(0, &pending.pending);
            }
            pending.result
        }

        pub async fn run_memory_frame_keep_pending(
            &mut self,
            frame: &PerceptionFrame,
            recall: &FinalizedMemoryRecall,
        ) -> (GpuPendingFrameResult, GpuMemoryContextDispatchReceipt) {
            let perception = GpuPerceptionUpload::try_from_frame(frame, &self.slots[0], 0).unwrap();
            let memory = GpuMemoryContextUpload::try_from_finalized(
                frame,
                recall,
                perception.frame_binding,
                &self.slots[0],
            )
            .unwrap();
            let physiology =
                super::test_physiology(frame.organism_id().raw(), &self.phenotypes[0]).unwrap();
            let memory = super::bind_chemistry_receptor_effects(
                memory,
                &self.phenotypes[0],
                &physiology,
                frame.tick(),
            )
            .unwrap();
            let decision = activity_decision_for(
                &self.phenotypes[0],
                &self.slots[0],
                frame,
                self.pipelines.next_dispatch_generation(),
                0,
                0,
                0,
                65_535,
            );
            let entries = [GpuActiveBatchEntry::with_memory(
                frame,
                &self.slots[0],
                &self.phenotypes[0],
                &decision,
                &memory,
            )];
            let batch = self
                .pipelines
                .build_active_batch(&self.plan, &entries, FRAME_BASE_WORDS)
                .unwrap();
            let receipt = batch.memory_context_bindings()[0].unwrap();
            let (records, pending_records, actual_readback_bytes) = self
                .pipelines
                .submit_closed_loop_frame(&self.device, &self.queue, &self.buffers, &batch)
                .await
                .unwrap();
            assert_eq!(records.len(), 1);
            assert_eq!(pending_records.len(), 1);
            self.transaction_generations[0] += 1;
            (
                GpuPendingFrameResult {
                    result: self.frame_result(records[0], actual_readback_bytes),
                    pending: pending_records[0],
                },
                receipt,
            )
        }

        /// Test the two production choice passes with fixed decoder outputs.
        /// The candidate and slot spectra still come from the normal batch packer.
        pub async fn fixed_logit_choice(
            &mut self,
            frame: &PerceptionFrame,
            recall: &FinalizedMemoryRecall,
            logits: &[u32],
            support: &[f32],
        ) -> (Option<u32>, Option<u32>, Vec<u32>) {
            assert_eq!(logits.len(), frame.candidates().len());
            assert_eq!(support.len(), logits.len());
            let slot = &self.slots[0];
            let phenotype = &self.phenotypes[0];
            let perception = GpuPerceptionUpload::try_from_frame(frame, slot, 0).unwrap();
            let memory = GpuMemoryContextUpload::try_from_finalized(
                frame,
                recall,
                perception.frame_binding,
                slot,
            )
            .unwrap();
            let physiology = super::test_physiology(frame.organism_id().raw(), phenotype).unwrap();
            let memory = super::bind_chemistry_receptor_effects(
                memory,
                phenotype,
                &physiology,
                frame.tick(),
            )
            .unwrap();
            let decision = activity_decision_for(
                phenotype,
                slot,
                frame,
                self.pipelines.next_dispatch_generation(),
                0,
                0,
                0,
                65_535,
            );
            let batch = self
                .pipelines
                .build_active_batch(
                    &self.plan,
                    &[GpuActiveBatchEntry::with_memory(
                        frame, slot, phenotype, &decision, &memory,
                    )],
                    FRAME_BASE_WORDS,
                )
                .unwrap();
            let mut payload = batch.frame_payload_words().to_vec();
            let tail = payload.len() - support.len();
            for (word, value) in payload[tail..].iter_mut().zip(support) {
                *word = value.to_bits();
            }
            let buffers = self.buffers.neural_buffers();
            let flags = GpuClassBucketBuffers::neural_binding_manifest().map(|binding| {
                wgpu::BindGroupLayoutEntry {
                    binding: binding.binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: matches!(
                                binding.access,
                                alife_gpu_backend::GpuBufferAccess::ReadOnly
                            ),
                        },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            binding.minimum_binding_size_bytes,
                        ),
                    },
                    count: None,
                }
            });
            let layout = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &flags,
                });
            let entries = buffers
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>();
            let binding = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries,
            });
            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(
                        alife_gpu_backend::CLOSED_LOOP_DECODE_WGSL.into(),
                    ),
                });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            for name in ["select_candidate", "decode_speech_payload"] {
                let pipeline =
                    self.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(name),
                            layout: Some(&pipeline_layout),
                            module: &shader,
                            entry_point: Some(name),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &binding, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            let record = slot.record();
            self.queue.write_buffer(
                buffers[4],
                0,
                bytemuck::cast_slice(batch.dispatch_header_words()),
            );
            self.queue
                .write_buffer(buffers[5], 0, bytemuck::cast_slice(&payload));
            self.queue.write_buffer(
                buffers[6],
                u64::from(record.candidate_logit_offset) * 4,
                bytemuck::cast_slice(logits),
            );
            self.queue.submit(Some(encoder.finish()));
            let data = self.read_all_mutable_words().await;
            let selection = record.selection_offset as usize;
            let speech = slot.word_ranges().speech_payload_words.start as usize;
            let decoded = data[speech + 2] & 0xff;
            let raw = record.candidate_logit_offset as usize;
            assert_eq!(data[record.diagnostic_offset as usize + 2], 0);
            self.pipelines.abandon_unsubmitted_batch(batch).unwrap();
            (
                (data[selection + 5] == 1).then_some(data[selection + 2]),
                decoded.checked_sub(1),
                data[raw..raw + logits.len()].to_vec(),
            )
        }

        pub async fn run_slot_keep_pending(
            &mut self,
            slot_index: usize,
            frame: &PerceptionFrame,
        ) -> GpuPendingFrameResult {
            let decision = activity_decision_for(
                &self.phenotypes[slot_index],
                &self.slots[slot_index],
                frame,
                self.pipelines.next_dispatch_generation(),
                0,
                0,
                0,
                65_535,
            );
            self.run_slot_keep_pending_with_decision(slot_index, frame, &decision)
                .await
        }

        async fn run_slot_keep_pending_with_decision(
            &mut self,
            slot_index: usize,
            frame: &PerceptionFrame,
            decision: &NeuralThrottleDecision,
        ) -> GpuPendingFrameResult {
            assert!(slot_index < SLOT_COUNT);
            let entries = [GpuActiveBatchEntry::new(
                frame,
                &self.slots[slot_index],
                &self.phenotypes[slot_index],
                decision,
            )];
            let batch = self
                .pipelines
                .build_active_batch(&self.plan, &entries, FRAME_BASE_WORDS)
                .unwrap();
            let (records, pending_records, actual_readback_bytes) = self
                .pipelines
                .submit_closed_loop_frame(&self.device, &self.queue, &self.buffers, &batch)
                .await
                .unwrap();
            assert_eq!(records.len(), 1);
            assert_eq!(pending_records.len(), 1);
            assert_eq!(
                actual_readback_bytes,
                alife_gpu_backend::GPU_CLOSED_LOOP_TICK_READBACK_BYTES as u64
            );
            let record = records[0];
            let pending = pending_records[0];
            assert_eq!(record.slot, self.slots[slot_index].record().slot);
            assert_eq!(
                record.slot_generation,
                self.slots[slot_index].record().slot_generation
            );
            assert!(record.active_activation_side <= 1);
            if record.status == 1 {
                self.transaction_generations[slot_index] += 1;
            } else {
                assert_eq!(record.status, 2);
                assert!(pending.words().iter().all(|word| *word == 0));
            }
            GpuPendingFrameResult {
                result: self.frame_result(record, actual_readback_bytes),
                pending,
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub async fn run_slot_with_pressure(
            &mut self,
            slot_index: usize,
            frame: &PerceptionFrame,
            completed_gpu_time_ns: u64,
            queue_depth: u32,
            logical_heap_pressure_q16: u32,
            brain_atp_fraction_q16: u32,
        ) -> (GpuFrameResult, NeuralThrottleDecision) {
            let decision = activity_decision_for(
                &self.phenotypes[slot_index],
                &self.slots[slot_index],
                frame,
                self.pipelines.next_dispatch_generation(),
                completed_gpu_time_ns,
                queue_depth,
                logical_heap_pressure_q16,
                brain_atp_fraction_q16,
            );
            let pending = self
                .run_slot_keep_pending_with_decision(slot_index, frame, &decision)
                .await;
            if pending.result.record.status == 1 {
                self.discard_pending_for_slot(slot_index, &pending.pending);
            }
            (pending.result, decision)
        }

        pub async fn run_slot_with_tampered_activity_digest(
            &mut self,
            slot_index: usize,
            frame: &PerceptionFrame,
        ) -> alife_gpu_backend::GpuClosedLoopError {
            let decision = activity_decision_for(
                &self.phenotypes[slot_index],
                &self.slots[slot_index],
                frame,
                self.pipelines.next_dispatch_generation(),
                0,
                0,
                0,
                65_535,
            );
            let entries = [GpuActiveBatchEntry::new(
                frame,
                &self.slots[slot_index],
                &self.phenotypes[slot_index],
                &decision,
            )];
            let mut batch = self
                .pipelines
                .build_active_batch(&self.plan, &entries, FRAME_BASE_WORDS)
                .unwrap();
            batch
                .tamper_activity_digest_for_hardware_diagnostic(0)
                .unwrap();
            self.pipelines
                .submit_closed_loop_frame(&self.device, &self.queue, &self.buffers, &batch)
                .await
                .unwrap_err()
        }

        pub async fn run_slot_expect_failure(
            &mut self,
            slot_index: usize,
            frame: &PerceptionFrame,
        ) -> alife_gpu_backend::GpuClosedLoopError {
            assert!(slot_index < SLOT_COUNT);
            let decision = activity_decision_for(
                &self.phenotypes[slot_index],
                &self.slots[slot_index],
                frame,
                self.pipelines.next_dispatch_generation(),
                0,
                0,
                0,
                65_535,
            );
            let entries = [GpuActiveBatchEntry::new(
                frame,
                &self.slots[slot_index],
                &self.phenotypes[slot_index],
                &decision,
            )];
            let batch = self
                .pipelines
                .build_active_batch(&self.plan, &entries, FRAME_BASE_WORDS)
                .unwrap();
            self.pipelines
                .submit_closed_loop_frame(&self.device, &self.queue, &self.buffers, &batch)
                .await
                .unwrap_err()
        }

        pub async fn run_frame_pair(
            &mut self,
            frames: [&PerceptionFrame; 2],
        ) -> [GpuFrameResult; 2] {
            let pending = self.run_frame_pair_keep_pending(frames).await;
            for (slot_index, row) in pending.iter().enumerate() {
                if row.result.record.status == 1 {
                    self.discard_pending_for_slot(slot_index, &row.pending);
                }
            }
            pending.map(|row| row.result)
        }

        pub async fn run_frame_pair_keep_pending(
            &mut self,
            frames: [&PerceptionFrame; 2],
        ) -> [GpuPendingFrameResult; 2] {
            let dispatch_generation = self.pipelines.next_dispatch_generation();
            let decisions = [
                activity_decision_for(
                    &self.phenotypes[0],
                    &self.slots[0],
                    frames[0],
                    dispatch_generation,
                    0,
                    0,
                    0,
                    65_535,
                ),
                activity_decision_for(
                    &self.phenotypes[1],
                    &self.slots[1],
                    frames[1],
                    dispatch_generation,
                    0,
                    0,
                    0,
                    65_535,
                ),
            ];
            let entries = [
                GpuActiveBatchEntry::new(
                    frames[0],
                    &self.slots[0],
                    &self.phenotypes[0],
                    &decisions[0],
                ),
                GpuActiveBatchEntry::new(
                    frames[1],
                    &self.slots[1],
                    &self.phenotypes[1],
                    &decisions[1],
                ),
            ];
            let batch = self
                .pipelines
                .build_active_batch(&self.plan, &entries, FRAME_BASE_WORDS)
                .unwrap();
            assert_eq!(batch.headers().len(), 2);
            assert!(batch
                .learning_headers()
                .iter()
                .all(|header| header.decoder_input_stride == 36));
            for (row, header) in batch.headers().iter().enumerate() {
                let row_base = row * alife_gpu_backend::GPU_ACTIVE_DISPATCH_ROW_WORDS;
                assert_eq!(header.candidate_offset as usize, row_base + 16);
                assert!(header.sensory_offset >= FRAME_BASE_WORDS);
                assert_eq!(header.candidate_count, 2);
            }
            assert!(batch.headers()[1].sensory_offset > batch.headers()[0].sensory_offset);
            let first_candidate = alife_gpu_backend::GpuCandidateRecord::from_words(
                &batch.dispatch_header_words()[16..24],
            )
            .unwrap();
            let first_candidate_one = alife_gpu_backend::GpuCandidateRecord::from_words(
                &batch.dispatch_header_words()[24..32],
            )
            .unwrap();
            let second_row = alife_gpu_backend::GPU_ACTIVE_DISPATCH_ROW_WORDS;
            let second_row_candidate = alife_gpu_backend::GpuCandidateRecord::from_words(
                &batch.dispatch_header_words()[second_row + 16..second_row + 24],
            )
            .unwrap();
            let second_row_candidate_one = alife_gpu_backend::GpuCandidateRecord::from_words(
                &batch.dispatch_header_words()[second_row + 24..second_row + 32],
            )
            .unwrap();
            assert!(first_candidate.feature_offset > 0);
            assert_eq!(
                first_candidate_one.feature_offset,
                first_candidate.feature_offset + 36
            );
            assert!(second_row_candidate.feature_offset > first_candidate.feature_offset);
            assert_eq!(
                second_row_candidate_one.feature_offset,
                second_row_candidate.feature_offset + 36
            );
            let (records, pending_records, actual_readback_bytes) = self
                .pipelines
                .submit_closed_loop_frame(&self.device, &self.queue, &self.buffers, &batch)
                .await
                .unwrap();
            assert_eq!(records.len(), 2);
            assert_eq!(pending_records.len(), 2);
            assert_eq!(
                actual_readback_bytes,
                2 * alife_gpu_backend::GPU_CLOSED_LOOP_TICK_READBACK_BYTES as u64
            );
            std::array::from_fn(|index| {
                let record = records[index];
                let pending = pending_records[index];
                assert_eq!(record.slot, self.slots[index].record().slot);
                assert_eq!(
                    record.slot_generation,
                    self.slots[index].record().slot_generation
                );
                if record.status == 1 {
                    self.transaction_generations[index] += 1;
                } else {
                    assert_eq!(record.status, 2);
                    assert!(pending.words().iter().all(|word| *word == 0));
                }
                GpuPendingFrameResult {
                    result: self.frame_result(record, actual_readback_bytes / 2),
                    pending,
                }
            })
        }

        pub fn discard_pending_for_slot(
            &mut self,
            slot_index: usize,
            pending: &alife_gpu_backend::GpuPendingEligibilityRecord,
        ) {
            assert!(slot_index < SLOT_COUNT);
            let discard = self
                .pipelines
                .discard_pending_eligibility_for_hardware_diagnostic(
                    &self.device,
                    &self.queue,
                    &self.buffers,
                    &self.slots[slot_index],
                    pending,
                    self.transaction_generations[slot_index],
                )
                .unwrap();
            self.transaction_generations[slot_index] += 1;
            assert_eq!(
                discard.transaction_generation(),
                self.transaction_generations[slot_index]
            );
        }

        fn frame_result(
            &self,
            record: GpuSelectionRecord,
            compact_readback_bytes: u64,
        ) -> GpuFrameResult {
            GpuFrameResult {
                adapter_identity: self.adapter_name.clone(),
                selection: CompactSelection {
                    candidate_index: record.candidate_index,
                    logit: f32::from_bits(record.logit_bits),
                    confidence_q16: record.confidence_q16,
                    status: record.status,
                    dispatch_generation: u64::from(record.dispatch_generation_lo)
                        | (u64::from(record.dispatch_generation_hi) << 32),
                },
                record,
                active_activation_side: record.active_activation_side,
                compact_readback_bytes,
            }
        }

        pub fn slot_for_test(&self, slot_index: usize) -> &GpuBrainSlot {
            &self.slots[slot_index]
        }

        pub async fn read_all_mutable_words(&self) -> Vec<u32> {
            let word_count = self.initial_mutable_state_words.len();
            let readback = empty_buffer(
                &self.device,
                "closed-loop-full-mutable-test-readback",
                (word_count * 4) as u64,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("closed-loop-full-mutable-test-copy"),
                });
            encoder.copy_buffer_to_buffer(
                self.buffers.neural_buffers()[6],
                0,
                &readback,
                0,
                (word_count * 4) as u64,
            );
            self.queue.submit(Some(encoder.finish()));
            map_words(&self.device, &readback, word_count).await
        }

        pub fn slot_mutable_snapshot(&self, all_words: &[u32], slot_index: usize) -> Vec<u32> {
            let ranges = self.slot_mutable_ranges(slot_index);
            let total = ranges.iter().map(std::ops::Range::len).sum();
            let mut snapshot = Vec::with_capacity(total);
            for range in ranges {
                snapshot.extend_from_slice(&all_words[range.start as usize..range.end as usize]);
            }
            snapshot
        }

        pub fn slot_learning_banks_snapshot(
            &self,
            all_words: &[u32],
            slot_index: usize,
        ) -> Vec<u32> {
            assert!(slot_index < SLOT_COUNT);
            let ranges = self.slots[slot_index].word_ranges();
            let learning_banks = [
                &ranges.lifetime_weight_words,
                &ranges.fast_weight_words,
                &ranges.recurrent_eligibility_words,
                &ranges.decoder_eligibility_words,
                &ranges.lifetime_weight_bank_1_words,
                &ranges.fast_weight_bank_1_words,
                &ranges.recurrent_eligibility_bank_1_words,
                &ranges.decoder_eligibility_bank_1_words,
            ];
            let total = learning_banks.iter().map(|range| range.len()).sum();
            let mut snapshot = Vec::with_capacity(total);
            for range in learning_banks {
                snapshot.extend_from_slice(&all_words[range.start as usize..range.end as usize]);
            }
            snapshot
        }

        pub fn write_stale_pending_word_with_valid_zero(&self, slot_index: usize, stale_word: u32) {
            assert!(slot_index < SLOT_COUNT);
            assert_ne!(stale_word, 0);
            let ranges = self.slots[slot_index].word_ranges();
            let mutable = self.buffers.neural_buffers()[6];
            self.queue.write_buffer(
                mutable,
                u64::from(ranges.learning_state_words.start + 3) * 4,
                bytemuck::bytes_of(&0_u32),
            );
            self.queue.write_buffer(
                mutable,
                u64::from(ranges.pending_eligibility_words.start) * 4,
                bytemuck::bytes_of(&stale_word),
            );
        }

        pub fn guard_canary_violations(&self, all_words: &[u32]) -> usize {
            all_words[all_words.len() - MUTABLE_GUARD_WORDS..]
                .iter()
                .filter(|word| **word != MUTABLE_GUARD_PATTERN)
                .count()
        }

        pub fn seed_active_eligibility(
            &self,
            slot_index: usize,
            recurrent_value: f32,
            decoder_value: f32,
        ) {
            assert!(slot_index < SLOT_COUNT);
            assert!(recurrent_value.is_finite() && decoder_value.is_finite());
            let ranges = self.slots[slot_index].word_ranges();
            let mutable = self.buffers.neural_buffers()[6];
            for (range, value) in [
                (&ranges.recurrent_eligibility_words, recurrent_value),
                (&ranges.decoder_eligibility_words, decoder_value),
            ] {
                let words = vec![value.to_bits(); range.len()];
                self.queue.write_buffer(
                    mutable,
                    u64::from(range.start) * 4,
                    bytemuck::cast_slice(&words),
                );
            }
        }

        fn slot_mutable_ranges(&self, slot_index: usize) -> Vec<std::ops::Range<u32>> {
            let ranges = self.slots[slot_index].word_ranges();
            vec![
                ranges.activation_a_words.clone(),
                ranges.activation_b_words.clone(),
                ranges.accumulator_words.clone(),
                ranges.homeostasis_words.clone(),
                ranges.lifetime_weight_words.clone(),
                ranges.fast_weight_words.clone(),
                ranges.recurrent_eligibility_words.clone(),
                ranges.decoder_eligibility_words.clone(),
                ranges.lifetime_weight_bank_1_words.clone(),
                ranges.fast_weight_bank_1_words.clone(),
                ranges.recurrent_eligibility_bank_1_words.clone(),
                ranges.decoder_eligibility_bank_1_words.clone(),
                ranges.encoded_input_words.clone(),
                ranges.candidate_logit_words.clone(),
                ranges.diagnostic_words.clone(),
                ranges.selection_words.clone(),
                ranges.extension_words.clone(),
                ranges.learning_state_words.clone(),
                ranges.pending_eligibility_words.clone(),
                ranges.replay_event_words.clone(),
                ranges.replay_sample_words.clone(),
                ranges.replay_span_words.clone(),
            ]
        }

        pub fn poison_activation_bank(&self, slot_index: usize, side: u32, value: f32) {
            assert!(slot_index < SLOT_COUNT);
            assert!(side <= 1);
            assert!(value.is_finite());
            let slot = &self.slots[slot_index];
            let range = if side == 0 {
                &slot.word_ranges().activation_a_words
            } else {
                &slot.word_ranges().activation_b_words
            };
            let poison = vec![value; slot.record().neuron_count as usize];
            self.queue.write_buffer(
                self.buffers.neural_buffers()[6],
                u64::from(range.start) * 4,
                bytemuck::cast_slice(&poison),
            );
        }

        pub fn foreign_same_tuple_batch_error(
            &mut self,
            phenotype: &BrainPhenotype,
            frame: &PerceptionFrame,
        ) -> alife_gpu_backend::GpuClosedLoopError {
            let mut foreign =
                GpuClassBucketPlan::new(BrainCapacityClass::n512(), SLOT_COUNT as u32).unwrap();
            let slot = foreign.insert_phenotype(0, 7, phenotype).unwrap();
            let decision = activity_decision_for(
                phenotype,
                &slot,
                frame,
                self.pipelines.next_dispatch_generation(),
                0,
                0,
                0,
                65_535,
            );
            self.pipelines
                .build_active_batch(
                    &foreign,
                    &[GpuActiveBatchEntry::new(frame, &slot, phenotype, &decision)],
                    FRAME_BASE_WORDS,
                )
                .unwrap_err()
        }

        pub fn oversized_frame_base_error(
            &mut self,
            frame: &PerceptionFrame,
        ) -> alife_gpu_backend::GpuClosedLoopError {
            let decision = activity_decision_for(
                &self.phenotypes[0],
                &self.slots[0],
                frame,
                self.pipelines.next_dispatch_generation(),
                0,
                0,
                0,
                65_535,
            );
            self.pipelines
                .build_active_batch(
                    &self.plan,
                    &[GpuActiveBatchEntry::new(
                        frame,
                        &self.slots[0],
                        &self.phenotypes[0],
                        &decision,
                    )],
                    1025,
                )
                .unwrap_err()
        }

        pub async fn run(&mut self, frames: [&PerceptionFrame; SLOT_COUNT]) -> BatchReadback {
            self.run_internal(frames, false).await
        }

        pub async fn run_with_complete_frame_payload_zeroed(
            &mut self,
            frames: [&PerceptionFrame; SLOT_COUNT],
        ) -> BatchReadback {
            self.run_internal(frames, true).await
        }

        async fn run_internal(
            &mut self,
            frames: [&PerceptionFrame; SLOT_COUNT],
            zero_complete_frame_payload: bool,
        ) -> BatchReadback {
            let dispatch_generation = self.pipelines.next_dispatch_generation();
            let decisions: [NeuralThrottleDecision; SLOT_COUNT] = std::array::from_fn(|index| {
                activity_decision_for(
                    &self.phenotypes[index],
                    &self.slots[index],
                    frames[index],
                    dispatch_generation,
                    0,
                    0,
                    0,
                    65_535,
                )
            });
            let entries = [
                GpuActiveBatchEntry::new(
                    frames[0],
                    &self.slots[0],
                    &self.phenotypes[0],
                    &decisions[0],
                ),
                GpuActiveBatchEntry::new(
                    frames[1],
                    &self.slots[1],
                    &self.phenotypes[1],
                    &decisions[1],
                ),
                GpuActiveBatchEntry::new(
                    frames[2],
                    &self.slots[2],
                    &self.phenotypes[2],
                    &decisions[2],
                ),
            ];
            let mut batch = self
                .pipelines
                .build_active_batch(&self.plan, &entries, FRAME_BASE_WORDS)
                .unwrap();
            if zero_complete_frame_payload {
                batch.zero_frame_payload_for_hardware_diagnostic();
                assert!(batch.frame_payload_words().iter().all(|word| *word == 0));
            }
            assert_eq!(
                batch.dispatch_header_words().len(),
                SLOT_COUNT * alife_gpu_backend::GPU_ACTIVE_DISPATCH_ROW_WORDS
            );
            assert!(batch
                .headers()
                .iter()
                .all(|header| header.sensory_offset >= FRAME_BASE_WORDS));
            assert_eq!(
                [
                    batch.headers()[0].candidate_count,
                    batch.headers()[1].candidate_count
                ],
                [1, 2]
            );
            for (row, header) in batch.headers().iter().enumerate() {
                let row_base = row * alife_gpu_backend::GPU_ACTIVE_DISPATCH_ROW_WORDS;
                assert_eq!(header.candidate_offset as usize, row_base + 16);
                let used = header.candidate_count as usize * 8;
                assert!(batch.dispatch_header_words()[row_base + 16 + used
                    ..row_base + alife_gpu_backend::GPU_PERCEPTION_DISPATCH_ROW_WORDS]
                    .iter()
                    .all(|word| *word == 0));
                let learning_start =
                    row_base + alife_gpu_backend::GPU_PERCEPTION_DISPATCH_ROW_WORDS;
                let learning_end = learning_start + alife_gpu_backend::GPU_LEARNING_HEADER_WORDS;
                assert_eq!(
                    &batch.dispatch_header_words()[learning_start..learning_end],
                    batch.learning_headers()[row].words()
                );
                assert!(batch.dispatch_header_words()[learning_end
                    ..learning_end + alife_gpu_backend::GPU_MEMORY_CONTEXT_HEADER_WORDS]
                    .iter()
                    .all(|word| *word == 0));
                assert_eq!(header.brain_slot_index as usize, row);
            }
            assert!(batch.headers()[1].sensory_offset > batch.headers()[0].sensory_offset);
            let neural = self.buffers.neural_buffers();
            self.queue.write_buffer(
                neural[4],
                0,
                bytemuck::cast_slice(batch.dispatch_header_words()),
            );
            self.queue.write_buffer(
                neural[5],
                0,
                bytemuck::cast_slice(batch.frame_payload_words()),
            );

            let receipt = self
                .pipelines
                .submit_encode_and_microsteps(&self.device, &self.queue, &batch)
                .unwrap();
            assert_eq!(
                receipt.max_microsteps_dispatched,
                self.slots
                    .iter()
                    .map(|slot| slot.record().microstep_count)
                    .max()
                    .unwrap()
            );
            let host_final_sides = (0..SLOT_COUNT)
                .map(|row| receipt.final_activation_side(row as u32).unwrap())
                .collect::<Vec<_>>();

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("closed-loop-bounded-readback"),
                });
            let mut destination = 0_u64;
            for slot in &self.slots {
                for range in [
                    &slot.word_ranges().activation_a_words,
                    &slot.word_ranges().activation_b_words,
                ] {
                    for neuron in &self.sample_indices {
                        encoder.copy_buffer_to_buffer(
                            neural[6],
                            u64::from(range.start + *neuron) * 4,
                            &self.manual_readback,
                            destination,
                            4,
                        );
                        destination += 4;
                    }
                }
                encoder.copy_buffer_to_buffer(
                    neural[6],
                    u64::from(slot.word_ranges().diagnostic_words.start) * 4,
                    &self.manual_readback,
                    destination,
                    (DIAGNOSTIC_WORDS * 4) as u64,
                );
                destination += (DIAGNOSTIC_WORDS * 4) as u64;
            }
            self.queue.submit(Some(encoder.finish()));
            let used_words = SLOT_COUNT * (self.sample_indices.len() * 2 + DIAGNOSTIC_WORDS);
            let words = map_words(&self.device, &self.manual_readback, used_words).await;
            let mut cursor = 0;
            let mut slots = Vec::with_capacity(SLOT_COUNT);
            for _ in 0..SLOT_COUNT {
                let activation_a = words[cursor..cursor + self.sample_indices.len()]
                    .iter()
                    .map(|v| f32::from_bits(*v))
                    .collect();
                cursor += self.sample_indices.len();
                let activation_b = words[cursor..cursor + self.sample_indices.len()]
                    .iter()
                    .map(|v| f32::from_bits(*v))
                    .collect();
                cursor += self.sample_indices.len();
                let diagnostic = &words[cursor..cursor + DIAGNOSTIC_WORDS];
                cursor += DIAGNOSTIC_WORDS;
                slots.push(SlotReadback {
                    activation_a,
                    activation_b,
                    active_tiles: diagnostic[0],
                    active_synapses: diagnostic[1],
                    finite_rejections: diagnostic[2],
                    gpu_active_side: diagnostic[3],
                });
            }
            BatchReadback {
                adapter_name: self.adapter_name.clone(),
                slots,
                host_final_sides,
                sample_indices: self.sample_indices.clone(),
                recurrent_sample_positions: self.recurrent_sample_positions.clone(),
                loop_sample_positions: self.loop_sample_positions.clone(),
                readback_bytes: (used_words * 4) as u64,
            }
        }
    }

    pub fn expected_cadence_counts(phenotype: &BrainPhenotype, microsteps: u32) -> (u32, u32) {
        let upload = GpuPhenotypeUpload::try_from(phenotype).unwrap();
        let mut tiles = 0_u32;
        let mut synapses = 0_u32;
        for step in 0..microsteps {
            for route in &upload.route_metadata {
                if cadence_fires(route.update_cadence_raw, step) {
                    tiles += upload
                        .projections
                        .iter()
                        .find(|p| p.route_index == route.route_index)
                        .unwrap()
                        .active_tile_count;
                    synapses += upload
                        .route_indices
                        .iter()
                        .filter(|raw| **raw == route.route_index)
                        .count() as u32;
                }
            }
        }
        (tiles, synapses)
    }

    fn derive_sample_indices(
        upload: &GpuPhenotypeUpload,
        neuron_count: u32,
    ) -> (Vec<u32>, Vec<usize>, Vec<usize>) {
        let encoder_target = upload
            .encoder_assignments
            .first()
            .expect("N512 fixture needs an encoder assignment")
            .target_neuron;
        let sensory_association_routes = upload
            .projections
            .iter()
            .filter(|route| {
                route.source_lobe_raw == LobeKind::PerceptualIntegration as u32
                    && route.target_lobe_raw == LobeKind::TemporalPredictive as u32
            })
            .map(|route| route.route_index)
            .collect::<Vec<_>>();
        let motor_loop_routes = upload
            .projections
            .iter()
            .filter(|route| {
                route.source_lobe_raw == LobeKind::ActionPlanning as u32
                    && route.target_lobe_raw == LobeKind::ActionPlanning as u32
            })
            .map(|route| route.route_index)
            .collect::<Vec<_>>();
        assert!(!motor_loop_routes.is_empty());

        let mut samples = vec![encoder_target];
        for target in 0..neuron_count {
            if samples.len() == MAX_SAMPLE_WORDS_PER_BANK {
                break;
            }
            let begin = upload.target_offsets[target as usize] as usize;
            let end = upload.target_offsets[target as usize + 1] as usize;
            if (begin..end).any(|row| motor_loop_routes.contains(&upload.route_indices[row]))
                && !samples.contains(&target)
            {
                samples.push(target);
                break;
            }
        }
        for target in 0..neuron_count {
            if samples.len() == MAX_SAMPLE_WORDS_PER_BANK {
                break;
            }
            let begin = upload.target_offsets[target as usize] as usize;
            let end = upload.target_offsets[target as usize + 1] as usize;
            if (begin..end)
                .any(|row| sensory_association_routes.contains(&upload.route_indices[row]))
                && !samples.contains(&target)
            {
                samples.push(target);
            }
        }
        for target in 0..neuron_count {
            if samples.len() == MAX_SAMPLE_WORDS_PER_BANK {
                break;
            }
            let begin = upload.target_offsets[target as usize];
            let end = upload.target_offsets[target as usize + 1];
            if begin < end && !samples.contains(&target) {
                samples.push(target);
            }
        }

        let recurrent_positions = samples
            .iter()
            .enumerate()
            .filter_map(|(position, target)| {
                (upload.target_offsets[*target as usize]
                    < upload.target_offsets[*target as usize + 1])
                    .then_some(position)
            })
            .collect::<Vec<_>>();
        let loop_positions = samples
            .iter()
            .enumerate()
            .filter_map(|(position, target)| {
                let begin = upload.target_offsets[*target as usize] as usize;
                let end = upload.target_offsets[*target as usize + 1] as usize;
                (begin < end
                    && (begin..end)
                        .any(|row| motor_loop_routes.contains(&upload.route_indices[row])))
                .then_some(position)
            })
            .collect::<Vec<_>>();
        assert!(!samples.is_empty());
        assert!(samples.len() <= MAX_SAMPLE_WORDS_PER_BANK);
        assert!(samples.iter().all(|index| *index < neuron_count));
        assert!(samples
            .iter()
            .enumerate()
            .all(|(index, value)| !samples[..index].contains(value)));
        assert!(samples.contains(&encoder_target));
        assert!(!recurrent_positions.is_empty());
        assert!(!loop_positions.is_empty());
        assert!(loop_positions.iter().all(|position| {
            let target = samples[*position] as usize;
            let begin = upload.target_offsets[target] as usize;
            let end = upload.target_offsets[target + 1] as usize;
            begin < end
                && (begin..end).any(|row| motor_loop_routes.contains(&upload.route_indices[row]))
        }));
        (samples, recurrent_positions, loop_positions)
    }

    fn cadence_fires(raw: u32, microstep: u32) -> bool {
        match raw {
            0 => true,
            1 | 2 => microstep.is_multiple_of(2),
            3 | 4 => microstep == 0,
            5 | 6 => false,
            _ => panic!("invalid cadence raw {raw}"),
        }
    }

    fn preflight_n512_limits(adapter: &wgpu::Adapter, capacity: &BrainCapacityClass) {
        let required = capacity.execution();
        let actual = adapter.limits();
        assert!(actual.max_buffer_size >= required.required_max_buffer_size());
        assert!(
            actual.max_storage_buffer_binding_size
                >= required.required_max_storage_buffer_binding_size()
        );
        assert!(actual.max_bind_groups >= required.required_max_bind_groups());
        assert!(
            actual.max_bindings_per_bind_group >= required.required_max_bindings_per_bind_group()
        );
        assert!(
            actual.max_storage_buffers_per_shader_stage
                >= required.required_max_storage_buffers_per_shader_stage()
        );
        assert!(
            actual.max_uniform_buffers_per_shader_stage
                >= required.required_max_uniform_buffers_per_shader_stage()
        );
        assert!(
            actual.max_dynamic_storage_buffers_per_pipeline_layout
                >= required.required_max_dynamic_storage_buffers_per_pipeline_layout()
        );
        assert!(
            actual.max_dynamic_uniform_buffers_per_pipeline_layout
                >= required.required_max_dynamic_uniform_buffers_per_pipeline_layout()
        );
        assert!(
            actual.max_compute_workgroup_storage_size
                >= required.required_max_compute_workgroup_storage_size()
        );
        assert!(
            actual.max_compute_workgroup_size_x >= required.required_max_compute_workgroup_size_x()
        );
        assert!(
            actual.max_compute_workgroup_size_y >= required.required_max_compute_workgroup_size_y()
        );
        assert!(
            actual.max_compute_workgroup_size_z >= required.required_max_compute_workgroup_size_z()
        );
        assert!(
            actual.max_compute_invocations_per_workgroup
                >= required.required_max_compute_invocations_per_workgroup()
        );
        assert!(
            actual.max_compute_workgroups_per_dimension
                >= required.required_max_compute_workgroups_per_dimension()
        );
        assert!(
            actual.min_storage_buffer_offset_alignment <= required.storage_offset_alignment_bytes()
        );
        assert!(
            actual.min_uniform_buffer_offset_alignment <= required.uniform_offset_alignment_bytes()
        );
        assert_eq!(required.required_feature_mask(), 1);
        assert_eq!(required.required_feature_mask_words(), 1);
    }

    fn initialized_storage(
        device: &wgpu::Device,
        label: &str,
        bytes: &[u8],
        copy_source: bool,
    ) -> wgpu::Buffer {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len().max(4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | if copy_source {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
            mapped_at_creation: true,
        });
        {
            let mut mapped = buffer.slice(..).get_mapped_range_mut();
            mapped.slice(..bytes.len()).copy_from_slice(bytes);
        }
        buffer.unmap();
        buffer
    }

    fn empty_storage(
        device: &wgpu::Device,
        label: &str,
        size: u64,
        copy_source: bool,
    ) -> wgpu::Buffer {
        empty_buffer(
            device,
            label,
            size,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | if copy_source {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
        )
    }

    fn empty_buffer(
        device: &wgpu::Device,
        label: &str,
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

    async fn map_words(device: &wgpu::Device, buffer: &wgpu::Buffer, count: usize) -> Vec<u32> {
        let slice = buffer.slice(..count as u64 * 4);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");
        receiver
            .recv()
            .expect("map callback dropped")
            .expect("readback map failed");
        let mapped = slice.get_mapped_range();
        let words = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        buffer.unmap();
        words
    }
}

#[cfg(feature = "gpu-tests")]
#[allow(unused_imports)]
pub use hardware::{
    expected_cadence_counts, BatchReadback, CompactSelection, DecoderLesionReceipt, GpuFrameResult,
    GpuPendingFrameResult, GpuPipelineFixture, SlotReadback,
};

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
) -> Result<(PerceptionFrame, alife_core::FinalizedMemoryRecall), alife_core::ScaffoldContractError>
{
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
    let bank = alife_core::MemoryBank::new(alife_core::MemoryBankConfig::new(
        8,
        64,
        4,
        0.72,
        Confidence::new(0.0)?,
    )?)?;
    bank.recall_frame(&draft)?.finalize(draft)
}

pub fn empty_recall(
    source: &PerceptionFrame,
) -> (PerceptionFrame, alife_core::FinalizedMemoryRecall) {
    try_empty_recall(source).unwrap()
}

#[cfg(feature = "gpu-tests")]
pub fn tick_chemistry_batch(
    backend: &mut alife_gpu_backend::GpuClosedLoopBackend,
    rows: &[(
        alife_gpu_backend::GpuBrainHandle,
        &BrainPhenotype,
        &alife_core::CreaturePhenotype,
        &PerceptionFrame,
    )],
) -> Result<
    Vec<(PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick)>,
    alife_core::ScaffoldContractError,
> {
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
        let upload =
            backend.prepare_memory_context_upload(handle, &frames[index], &recalls[index])?;
        uploads.push(bind_chemistry_receptor_effects(
            upload,
            brain,
            physiology,
            frames[index].tick(),
        )?);
    }

    let inputs = rows
        .iter()
        .copied()
        .enumerate()
        .map(|(index, (handle, _, _, _))| {
            alife_gpu_backend::GpuClosedLoopMemoryTickInput::try_new(
                handle,
                &frames[index],
                &uploads[index],
            )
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
) -> Result<
    (PerceptionFrame, alife_gpu_backend::GpuClosedLoopTick),
    alife_core::ScaffoldContractError,
> {
    tick_chemistry_batch(backend, &[(handle, brain, physiology, source)])?
        .into_iter()
        .next()
        .ok_or(alife_core::ScaffoldContractError::InvalidDecisionEvidence)
}

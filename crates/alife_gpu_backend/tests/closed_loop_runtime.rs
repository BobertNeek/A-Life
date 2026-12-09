mod support;

use alife_core::ScaffoldContractError;
use alife_gpu_backend::{GpuBrainHandle, GpuClosedLoopBackend, GpuRuntimeProfile};

#[test]
fn required_gpu_api_is_public_without_constructing_a_device() {
    let _factory: fn(GpuRuntimeProfile) -> Result<GpuClosedLoopBackend, ScaffoldContractError> =
        GpuClosedLoopBackend::new_required;
    let _opaque_capability = std::mem::size_of::<GpuBrainHandle>();
    let profile = GpuRuntimeProfile::production_v1();
    assert_eq!(
        profile.logical_neural_heap_budget_bytes,
        2 * 1024 * 1024 * 1024
    );
    assert_eq!(
        profile.physical_allocation_ceiling_bytes,
        2 * 1024 * 1024 * 1024
    );
    assert_eq!(profile.max_hot_brains, 500);
    assert_eq!(profile.growth_chunk_slots, 32);
}

#[cfg(feature = "gpu-tests")]
mod hardware {
    use alife_core::{
        ActionCandidate, ActionKind, ActionTarget, BodySnapshot, BrainCapacityClass,
        CandidateActionFamily, CandidateFeatureVector, CandidateObservationRef, Confidence,
        DurationTicks, HomeostaticSnapshot, NormalizedScalar, OrganismId, PerceptionFrame, Pose,
        ScaffoldContractError, SensorProfile, SensorProfileProvenance, SensoryAbiVersion,
        SensoryChannels, SensorySnapshot, Tick, Vec3f, Velocity,
    };
    use alife_gpu_backend::{
        GpuBackendState, GpuBrainHandle, GpuClosedLoopBackend, GpuClosedLoopTick,
        GpuRuntimeProfile, GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
    };

    use super::support::{
        n512_phenotype, perception_frame_for_profile_at_tick, phenotype_for_capacity_at_maturation,
    };

    fn small_profile() -> GpuRuntimeProfile {
        super::support::scaling::bounded_profile(128 * 1024 * 1024, 128 * 1024 * 1024, 8, 2)
    }

    fn required_backend() -> GpuClosedLoopBackend {
        GpuClosedLoopBackend::new_required(small_profile()).expect("local required GPU backend")
    }

    fn discard_tick(backend: &mut GpuClosedLoopBackend, tick: &GpuClosedLoopTick) {
        let receipt = backend
            .discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity())
            .expect("non-learning runtime fixture explicitly discards staged eligibility");
        assert_eq!(
            receipt.discarded_staging_generation,
            tick.pending_eligibility
                .identity()
                .staging_eligibility_generation()
        );
    }

    #[test]
    fn fresh_brain_prioritizes_cued_food_and_acute_danger() {
        let mut backend = required_backend();
        let capacity = BrainCapacityClass::n2048();
        let phenotype = phenotype_for_capacity_at_maturation(
            capacity,
            0x5A7E_0003,
            1.0,
            SensorProfile::PrivilegedAffordanceV1,
        );
        let physiology = super::support::test_physiology(0x5A7E_0003, &phenotype).unwrap();
        for (case, hunger, pain, expected) in [(0_u64, 0.98, 0.0, 2_u16), (1_u64, 0.0, 0.98, 3_u16)]
        {
            let organism = OrganismId(0x5A7E_0100 + case);
            let handle = backend.insert_brain(organism, phenotype.clone()).unwrap();
            let tick = Tick::new(20);
            let base = perception_frame_for_profile_at_tick(
                organism.raw(),
                tick.raw(),
                SensorProfile::PrivilegedAffordanceV1,
                false,
                1,
            );
            let mut drives = HomeostaticSnapshot::baseline(tick).drives;
            drives.hunger = hunger;
            drives.pain = pain;
            let homeostasis = HomeostaticSnapshot::new(
                tick,
                drives,
                HomeostaticSnapshot::baseline(tick).hormones,
            )
            .unwrap();
            let mut food = CandidateFeatureVector::zero();
            food.0[15] = 0.8;
            let specs = [
                (
                    ActionKind::Idle,
                    CandidateActionFamily::Idle,
                    CandidateFeatureVector::zero(),
                ),
                (ActionKind::Move, CandidateActionFamily::Approach, food),
                (ActionKind::Interact, CandidateActionFamily::Ingest, food),
                (ActionKind::Move, CandidateActionFamily::Avoid, {
                    let mut hazard = CandidateFeatureVector::zero();
                    hazard.0[15] = -0.8;
                    hazard
                }),
            ];
            let candidates = specs
                .into_iter()
                .enumerate()
                .map(|(index, (kind, family, features))| {
                    ActionCandidate::new(
                        index as u16,
                        alife_core::ActionId(700 + index as u32),
                        kind,
                        family,
                        CandidateObservationRef::None,
                        ActionTarget::NONE,
                        features,
                        Confidence::new(1.0).unwrap(),
                        NormalizedScalar::new(0.0).unwrap(),
                        DurationTicks::new(1),
                        DurationTicks::new(1),
                    )
                    .unwrap()
                })
                .collect();
            let frame = PerceptionFrame::new(
                organism,
                tick,
                SensorProfile::PrivilegedAffordanceV1,
                base.sensory().clone(),
                base.body(),
                homeostasis,
                candidates,
                base.profile_provenance(),
                Vec::new(),
            )
            .unwrap();
            let (frame, recall) = super::support::empty_recall(&frame);
            let memory = backend
                .prepare_memory_context_upload(handle, &frame, &recall)
                .unwrap();
            let memory = super::support::bind_chemistry_receptor_effects(
                memory,
                &phenotype,
                &physiology,
                tick,
            )
            .unwrap();
            let input =
                alife_gpu_backend::GpuClosedLoopMemoryTickInput::try_new(handle, &frame, &memory)
                    .unwrap();
            let batch =
                alife_gpu_backend::GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
            let result = backend.tick_memory_batch(&batch).unwrap().remove(0);
            assert_eq!(result.selection.candidate_index, expected);
            discard_tick(&mut backend, &result);
            backend.remove_brain(handle).unwrap();
        }
    }

    #[cfg(feature = "training-rollout")]
    #[test]
    fn grounded_language_and_private_prior_reach_gpu_encoder_separately() {
        let mut backend = required_backend();
        let capacity = BrainCapacityClass::n2048();
        let mut genome = alife_core::BrainGenome::scaffold(92, capacity.id());
        genome
            .sensor_layout
            .channels
            .push(alife_core::SensorChannelGene {
                kind: alife_core::SensorChannelKind::Hearing,
                receptor_count: 32,
                target_lobe: alife_core::LobeKind::PerceptualIntegration,
                enabled_at_maturation: 0,
            });
        let development = alife_core::DevelopmentState::new(
            genome.id,
            Tick::ZERO,
            NormalizedScalar::new(1.0).unwrap(),
        );
        let phenotype = alife_core::PhenotypeCompiler::compile_testing_procedural_baseline(
            &genome,
            &capacity,
            &development,
            SensorProfile::GroundedTerrainVisionV1,
        )
        .unwrap();
        let physiology = super::support::test_physiology(92, &phenotype).unwrap();
        let mut encoded = Vec::new();
        for (index, (heard, prior)) in [
            (None, None),
            (Some(1), None),
            (Some(2), None),
            (None, Some(1)),
        ]
        .into_iter()
        .enumerate()
        {
            let id = OrganismId(index as u64 + 1);
            let at = Tick::new(220);
            let base = PerceptionFrame::new(
                id,
                at,
                SensorProfile::GroundedTerrainVisionV1,
                SensorySnapshot::new(
                    id,
                    at,
                    Vec3f::ZERO,
                    SensoryChannels::ZERO,
                    Default::default(),
                )
                .unwrap(),
                BodySnapshot {
                    pose: Pose::IDENTITY,
                    velocity: Velocity::ZERO,
                },
                HomeostaticSnapshot::baseline(at),
                vec![ActionCandidate::new(
                    0,
                    alife_core::ActionId(1),
                    ActionKind::Idle,
                    CandidateActionFamily::Idle,
                    CandidateObservationRef::None,
                    ActionTarget::NONE,
                    CandidateFeatureVector::zero(),
                    Confidence::new(1.0).unwrap(),
                    NormalizedScalar::new(0.0).unwrap(),
                    DurationTicks::new(1),
                    DurationTicks::new(1),
                )
                .unwrap()],
                SensorProfileProvenance::new(
                    SensorProfile::GroundedTerrainVisionV1,
                    SensoryAbiVersion::CURRENT,
                    at,
                )
                .unwrap(),
                Vec::new(),
            )
            .unwrap();
            let mut sensory = base.sensory().clone();
            if let Some(token) = heard {
                sensory.language_context.heard_tokens[0] = Some(alife_core::HeardToken {
                    utterance_id: alife_core::UtteranceId::new(1).unwrap(),
                    sequence_position: 0,
                    source_kind: alife_core::UtteranceSourceKind::Teacher,
                    speaker_id: None,
                    addressee: Some(id),
                    source_entity: None,
                    token_id: token,
                    source_position: Vec3f::new(1.0, 0.0, 0.0),
                    confidence: Confidence::new(1.0).unwrap(),
                    teacher_channel: Some(alife_core::TeacherPerceptionChannel::Hearing),
                });
            }
            if let Some(code) = prior {
                sensory.semantic_context = Some(alife_core::SemanticContextRef {
                    feature_flags: alife_core::ContextFeatureFlags::NONE,
                    confidence: Confidence::new(0.2).unwrap(),
                    compressed_codes: vec![alife_core::CompressedSemanticCode {
                        codebook_id: 1,
                        code,
                        salience: NormalizedScalar::new(1.0).unwrap(),
                    }],
                    salience: Vec::new(),
                });
            }
            let frame = PerceptionFrame::new(
                id,
                base.tick(),
                base.sensor_profile(),
                sensory,
                base.body(),
                *base.homeostasis(),
                base.candidates().to_vec(),
                SensorProfileProvenance::new(
                    base.sensor_profile(),
                    SensoryAbiVersion::CURRENT,
                    base.tick(),
                )
                .unwrap(),
                Vec::new(),
            )
            .unwrap();
            assert_eq!(frame.sensory().channels, base.sensory().channels);
            assert_eq!(frame.candidates(), base.candidates());
            let handle = backend.insert_brain(id, phenotype.clone()).unwrap();
            let (frame, recall) =
                super::support::try_empty_recall(&frame).expect("language frame recall");
            let upload = backend
                .prepare_memory_context_upload(handle, &frame, &recall)
                .expect("language context upload");
            let upload = super::support::bind_chemistry_receptor_effects(
                upload,
                &phenotype,
                &physiology,
                frame.tick(),
            )
            .expect("language receptor effects");
            let input =
                alife_gpu_backend::GpuClosedLoopMemoryTickInput::try_new(handle, &frame, &upload)
                    .expect("language tick binding");
            let batch = alife_gpu_backend::GpuClosedLoopMemoryBatchInput::try_new(vec![input])
                .expect("language batch");
            let before = backend
                .capture_training_state(handle, frame.tick())
                .expect("pre-dispatch training snapshot");
            let retained_words = before.mutable_words.clone();
            let tick = backend
                .tick_memory_batch(&batch)
                .expect("language GPU dispatch")
                .remove(0);
            let state = backend
                .capture_training_state(handle, frame.tick())
                .unwrap();
            assert!(std::sync::Arc::ptr_eq(&before.phenotype, &state.phenotype));
            assert_eq!(state.phenotype.as_ref(), &phenotype);
            assert_ne!(before.mutable_words.as_ptr(), state.mutable_words.as_ptr());
            assert_ne!(before.mutable_words, state.mutable_words);
            assert_eq!(before.mutable_words, retained_words);
            if index == 0 {
                eprintln!(
                    "training capture: full_mutable_snapshot_bytes={}, compiled_synapses={}; immutable graph shared across pre/post dispatch",
                    state.mutable_words.len() * std::mem::size_of::<u32>(),
                    state.phenotype.synapses().len(),
                );
            }
            let range = state.brain_slot.word_ranges().encoded_input_words.clone();
            encoded.push(
                state.mutable_words[(range.start - state.mutable_word_base) as usize
                    ..(range.end - state.mutable_word_base) as usize]
                    .to_vec(),
            );
            discard_tick(&mut backend, &tick);
            backend.remove_brain(handle).unwrap();
        }
        assert!(encoded[0] != encoded[1], "heard word must reach neurons");
        assert!(
            encoded[1] != encoded[2],
            "different nouns must have different neural input"
        );
        assert!(
            encoded[0] != encoded[3],
            "bounded private hint must reach neurons"
        );
        assert!(
            encoded[1] != encoded[3],
            "private prior is distinct from hearing"
        );
    }

    #[cfg(feature = "training-rollout")]
    #[test]
    fn visible_object_ports_match_cpu_encoding_on_gpu() {
        super::support::visible_object_parity::assert_visible_object_ports_match_cpu_encoding(
            &mut required_backend(),
        );
    }

    fn assert_tick_identity(
        tick: &GpuClosedLoopTick,
        handle: GpuBrainHandle,
        frame: &alife_core::PerceptionFrame,
        receipt_generation: u64,
    ) {
        assert_eq!(tick.handle, handle);
        assert_eq!(tick.base_digest, frame.base_digest());
        assert_eq!(tick.frame_digest, frame.frame_digest());
        assert_eq!(
            tick.compact_readback_bytes,
            GPU_CLOSED_LOOP_TICK_READBACK_BYTES
        );
        assert_eq!(tick.hardware_receipt_generation, receipt_generation);
        assert_ne!(tick.dispatch_generation, 0);
        assert!(tick.active_activation_side <= 1);
        let candidate = &frame.candidates()[usize::from(tick.selection.candidate_index)];
        assert_eq!(tick.selection.confidence, candidate.sensor_confidence);
        assert!(tick.selection.logit.is_finite());
        assert!(tick.selection.active_tiles > 0);
        assert!(tick.selection.active_synapses > 0);
    }

    fn vocalize_frame(organism_id: OrganismId, tick: Tick) -> PerceptionFrame {
        let profile = SensorProfile::PrivilegedAffordanceV1;
        let sensory = SensorySnapshot::new(
            organism_id,
            tick,
            Vec3f::ZERO,
            SensoryChannels::ZERO,
            Default::default(),
        )
        .unwrap();
        let candidate = ActionCandidate::new(
            0,
            ActionKind::Vocalize.canonical_id(),
            ActionKind::Vocalize,
            CandidateActionFamily::Other,
            CandidateObservationRef::None,
            ActionTarget::NONE,
            CandidateFeatureVector::zero(),
            Confidence::new(1.0).unwrap(),
            NormalizedScalar::new(0.01).unwrap(),
            DurationTicks::new(1),
            DurationTicks::new(1),
        )
        .unwrap();
        PerceptionFrame::new(
            organism_id,
            tick,
            profile,
            sensory,
            BodySnapshot {
                pose: Pose::IDENTITY,
                velocity: Velocity::ZERO,
            },
            HomeostaticSnapshot::baseline(tick),
            vec![candidate],
            SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, tick).unwrap(),
            Vec::new(),
        )
        .unwrap()
    }

    fn install_synthetic_acquired_speech_weights(
        backend: &mut GpuClosedLoopBackend,
        handle: GpuBrainHandle,
        organism: OrganismId,
        phenotype: &alife_core::BrainPhenotype,
    ) -> GpuBrainHandle {
        let upload = alife_gpu_backend::GpuPhenotypeUpload::try_from(phenotype)
            .expect("synthetic speech fixture uses the exact phenotype upload metadata");
        let mut parts = backend
            .snapshot_brain(handle, Tick::new(219))
            .expect("synthetic speech fixture snapshots the inserted GPU brain")
            .into_parts();
        let speech_rows = upload
            .decoder_eligibility_metadata
            .iter()
            .filter(|row| row.decoder_head == alife_core::DecoderHeadKind::SpeechPayload.raw())
            .collect::<Vec<_>>();
        assert_eq!(speech_rows.len(), 32 * 32);
        // Synthetic acquired-weight fixture only; this is not evidence of learned speech competence.
        for metadata in &speech_rows {
            let global = metadata.global_synapse_id as usize;
            let genetic = *upload
                .genetic_weights
                .get(global)
                .expect("speech metadata references an exact genetic weight");
            assert!(genetic > 0.0);
            assert_eq!(parts.lifetime_bank_0_bits[global], 0.0_f32.to_bits());
            assert_eq!(parts.lifetime_bank_1_bits[global], 0.0_f32.to_bits());
            assert_eq!(parts.fast_bank_0_bits[global], 0.0_f32.to_bits());
            assert_eq!(parts.fast_bank_1_bits[global], 0.0_f32.to_bits());
            let synthetic_acquired_weight = -2.0 * genetic;
            parts.lifetime_bank_0_bits[global] = synthetic_acquired_weight.to_bits();
            parts.lifetime_bank_1_bits[global] = synthetic_acquired_weight.to_bits();
        }
        let snapshot = alife_gpu_backend::GpuBrainCheckpointSnapshot::try_from_parts(parts)
            .expect("synthetic acquired speech weights form a valid checkpoint");
        backend.remove_brain(handle).unwrap();
        let receipt = backend
            .restore_brain(
                organism,
                phenotype.clone(),
                alife_gpu_backend::GpuBrainRestoreRequest::try_new(snapshot).unwrap(),
            )
            .expect("synthetic acquired speech weights restore through the public API");
        assert!(receipt.pending_eligibility.is_none());
        receipt.handle
    }

    #[test]
    fn mixed_n512_n1024_n2048_uses_one_submit_generation_kernel_set_and_input_order() {
        let mut backend = required_backend();
        let phenotypes = [
            phenotype_for_capacity_at_maturation(
                BrainCapacityClass::n512(),
                81,
                0.35,
                SensorProfile::PrivilegedAffordanceV1,
            ),
            phenotype_for_capacity_at_maturation(
                BrainCapacityClass::n1024(),
                82,
                0.35,
                SensorProfile::PrivilegedAffordanceV1,
            ),
            phenotype_for_capacity_at_maturation(
                BrainCapacityClass::n2048(),
                83,
                0.35,
                SensorProfile::PrivilegedAffordanceV1,
            ),
        ];
        let handles = [
            backend
                .insert_brain(OrganismId(1), phenotypes[0].clone())
                .unwrap(),
            backend
                .insert_brain(OrganismId(2), phenotypes[1].clone())
                .unwrap(),
            backend
                .insert_brain(OrganismId(3), phenotypes[2].clone())
                .unwrap(),
        ];
        let physiologies = [
            super::support::test_physiology(81, &phenotypes[0]).unwrap(),
            super::support::test_physiology(82, &phenotypes[1]).unwrap(),
            super::support::test_physiology(83, &phenotypes[2]).unwrap(),
        ];
        let frames = [
            perception_frame_for_profile_at_tick(
                1,
                100,
                SensorProfile::PrivilegedAffordanceV1,
                true,
                2,
            ),
            perception_frame_for_profile_at_tick(
                2,
                100,
                SensorProfile::PrivilegedAffordanceV1,
                false,
                1,
            ),
            perception_frame_for_profile_at_tick(
                3,
                100,
                SensorProfile::PrivilegedAffordanceV1,
                true,
                2,
            ),
        ];
        let order = [2_usize, 0, 1];
        let ordered_batch = order.map(|index| {
            (
                handles[index],
                &phenotypes[index],
                &physiologies[index],
                &frames[index],
            )
        });
        let bound_ticks =
            super::support::tick_chemistry_batch(&mut backend, &ordered_batch).unwrap();
        let ticks = bound_ticks.iter().map(|(_, tick)| tick).collect::<Vec<_>>();
        assert_eq!(ticks.len(), 3);
        assert_eq!(
            ticks.iter().map(|tick| tick.handle).collect::<Vec<_>>(),
            order.map(|index| handles[index])
        );
        assert!(ticks
            .iter()
            .all(|tick| tick.dispatch_generation == ticks[0].dispatch_generation));
        assert!(ticks
            .iter()
            .all(|tick| tick.compact_readback_bytes == GPU_CLOSED_LOOP_TICK_READBACK_BYTES));
        assert_eq!(
            backend.last_compact_readback_bytes_for_test(),
            3 * GPU_CLOSED_LOOP_TICK_READBACK_BYTES
        );
        assert_eq!(backend.completed_dispatch_count(), 1);
        assert_eq!(backend.perception_upload_count(), 3);
        assert_eq!(backend.completed_selection_count(), 3);
        for ((frame, tick), index) in bound_ticks.iter().zip(order) {
            assert_eq!(
                tick.handle.phenotype_hash(),
                phenotypes[index].phenotype_hash()
            );
            assert_tick_identity(
                tick,
                handles[index],
                frame,
                backend.hardware_receipt().generation,
            );
        }
    }

    #[test]
    fn n2048_vocalize_payload_is_authored_by_the_gpu_speech_head() {
        let mut backend = required_backend();
        let organism = OrganismId(21);
        let phenotype = phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n2048(),
            92,
            0.35,
            SensorProfile::PrivilegedAffordanceV1,
        );
        assert!(phenotype.speech_decoder().is_some());
        let physiology = super::support::test_physiology(92, &phenotype).unwrap();
        let handle = backend.insert_brain(organism, phenotype.clone()).unwrap();
        let handle =
            install_synthetic_acquired_speech_weights(&mut backend, handle, organism, &phenotype);
        let frame = vocalize_frame(organism, Tick::new(220));
        // The production encoder requires a tick-bound chemistry receptor frame.
        let (frame, tick) = super::support::tick_with_receptors(
            &mut backend,
            handle,
            &phenotype,
            &physiology,
            &frame,
        )
        .unwrap();
        assert_eq!(
            frame.candidates()[usize::from(tick.selection.candidate_index)].kind,
            ActionKind::Vocalize
        );
        let payload = tick
            .speech_payload
            .as_ref()
            .expect("the deterministic N2048 fixture emits a GPU speech payload");
        assert!(!payload.tokens.is_empty());
        assert!(payload.tokens.len() <= 6);
        discard_tick(&mut backend, &tick);
    }

    #[test]
    fn removed_handle_is_stale_after_generation_checked_slot_reuse() {
        let mut backend = required_backend();
        let first_phenotype = n512_phenotype(61);
        let first_physiology = super::support::test_physiology(61, &first_phenotype).unwrap();
        let first = backend
            .insert_brain(OrganismId(1), first_phenotype.clone())
            .unwrap();
        let first_frame = perception_frame_for_profile_at_tick(
            1,
            100,
            SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        let first_tick = super::support::tick_with_receptors(
            &mut backend,
            first,
            &first_phenotype,
            &first_physiology,
            &first_frame,
        )
        .unwrap()
        .1;
        assert_eq!(first_tick.active_activation_side, 1);
        discard_tick(&mut backend, &first_tick);
        backend.remove_brain(first).unwrap();
        assert_eq!(
            backend.remove_brain(first).unwrap_err(),
            ScaffoldContractError::BrainOwnershipMismatch
        );
        let second_phenotype = n512_phenotype(62);
        let second_physiology = super::support::test_physiology(62, &second_phenotype).unwrap();
        let second = backend
            .insert_brain(OrganismId(2), second_phenotype.clone())
            .unwrap();
        assert_eq!(first.slot(), second.slot());
        assert_ne!(first.generation(), second.generation());
        let frame = perception_frame_for_profile_at_tick(
            1,
            100,
            SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        assert_eq!(
            backend.tick_batch(&[(first, frame)]).unwrap_err(),
            ScaffoldContractError::BrainOwnershipMismatch
        );
        assert_eq!(backend.completed_dispatch_count(), 1);
        assert_eq!(backend.perception_upload_count(), 1);
        let second_frame = perception_frame_for_profile_at_tick(
            2,
            101,
            SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        let second_tick = super::support::tick_with_receptors(
            &mut backend,
            second,
            &second_phenotype,
            &second_physiology,
            &second_frame,
        )
        .unwrap()
        .1;
        assert_eq!(second_tick.active_activation_side, 1);
    }

    #[test]
    fn device_loss_is_fail_stop_and_never_switches_policy() {
        let mut backend = required_backend();
        let n512 = n512_phenotype(71);
        let n512_physiology = super::support::test_physiology(71, &n512).unwrap();
        let handle_a = backend.insert_brain(OrganismId(1), n512.clone()).unwrap();
        let n1024 = phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n1024(),
            72,
            0.35,
            SensorProfile::PrivilegedAffordanceV1,
        );
        let n1024_physiology = super::support::test_physiology(72, &n1024).unwrap();
        let handle_b = backend.insert_brain(OrganismId(2), n1024.clone()).unwrap();
        backend.force_device_lost_after_next_submit_for_test();
        let frame_a = perception_frame_for_profile_at_tick(
            1,
            100,
            SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        let frame_b = perception_frame_for_profile_at_tick(
            2,
            100,
            SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        assert_eq!(
            super::support::tick_chemistry_batch(
                &mut backend,
                &[
                    (handle_a, &n512, &n512_physiology, &frame_a),
                    (handle_b, &n1024, &n1024_physiology, &frame_b),
                ],
            )
            .unwrap_err(),
            ScaffoldContractError::NeuralBackendUnavailable
        );
        assert!(matches!(
            backend.state(),
            GpuBackendState::DeviceLost { .. }
        ));
        assert_eq!(backend.completed_dispatch_count(), 0);
        assert_eq!(backend.completed_selection_count(), 0);

        let later_a = perception_frame_for_profile_at_tick(
            1,
            101,
            SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        let later_b = perception_frame_for_profile_at_tick(
            2,
            101,
            SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        let uploads = backend.perception_upload_count();
        assert_eq!(
            backend.tick_batch(&[(handle_a, later_a)]).unwrap_err(),
            ScaffoldContractError::NeuralBackendUnavailable
        );
        assert_eq!(
            backend.tick_batch(&[(handle_b, later_b)]).unwrap_err(),
            ScaffoldContractError::NeuralBackendUnavailable
        );
        assert_eq!(backend.perception_upload_count(), uploads);
        assert_eq!(backend.completed_selection_count(), 0);
        assert_eq!(
            backend.remove_brain(handle_a).unwrap_err(),
            ScaffoldContractError::NeuralBackendUnavailable
        );
        assert_eq!(
            backend.remove_brain(handle_b).unwrap_err(),
            ScaffoldContractError::NeuralBackendUnavailable
        );
    }
}

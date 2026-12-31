mod runtime_core {
    use crate::discard_tick;
    use crate::support::{
        self, make_candidate, n512_phenotype, perception_frame_for_profile_at_tick,
        phenotype_for_capacity_at_maturation,
    };
    use alife_core::{
        ActionKind, ActionTarget, BrainCapacityClass, CandidateActionFamily, CandidateFeatureVector,
        CandidateObservationRef, ContractError, HomeostaticSnapshot, NormalizedScalar, OrganismId, PerceptionFrame,
        SensorProfile, Tick,
    };
    use alife_gpu_backend::{
        GpuBackendState, GpuBrainHandle, GpuClosedLoopBackend, GpuClosedLoopTick, GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
    };

    fn required_backend() -> GpuClosedLoopBackend {
        GpuClosedLoopBackend::new_required(support::scaling::bounded_profile(
            128 * 1024 * 1024,
            128 * 1024 * 1024,
            8,
            2,
        ))
        .expect("local required GPU backend")
    }

    #[test]
    fn fresh_brain_prioritizes_cued_food_and_acute_danger() {
        let mut backend = required_backend();
        let phenotype = phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n2048(),
            0x5A7E_0003,
            1.0,
            SensorProfile::PrivilegedAffordanceV1,
        );
        let physiology = support::test_physiology(0x5A7E_0003, &phenotype).unwrap();
        let mut food = CandidateFeatureVector::zero();
        food.0[15] = 0.8;
        let mut hazard = CandidateFeatureVector::zero();
        // Avoidance uses contact chemistry or, at a distance, observed bearing.
        (hazard.0[15], hazard.0[18]) = (-0.8, 1.0);
        let specs = [
            (ActionKind::Idle, CandidateActionFamily::Idle, CandidateFeatureVector::zero()),
            (ActionKind::Move, CandidateActionFamily::Approach, food),
            (ActionKind::Interact, CandidateActionFamily::Ingest, food),
            (ActionKind::Move, CandidateActionFamily::Avoid, hazard),
        ];
        for (case, hunger, pain, expected) in [(0_u64, 0.98, 0.0, 2_u16), (1_u64, 0.0, 0.98, 3_u16)] {
            let (organism, tick) = (OrganismId(0x5A7E_0100 + case), Tick::new(20));
            let handle = backend.insert_brain(organism, phenotype.clone()).unwrap();
            let base = perception_frame_for_profile_at_tick(
                organism.raw(),
                tick.raw(),
                SensorProfile::PrivilegedAffordanceV1,
                false,
                1,
            );
            let mut drives = HomeostaticSnapshot::baseline(tick).drives;
            (drives.hunger, drives.pain) = (hunger, pain);
            let homeostasis =
                HomeostaticSnapshot::new(tick, drives, HomeostaticSnapshot::baseline(tick).hormones).unwrap();
            let candidates = specs
                .iter()
                .enumerate()
                .map(|(i, &(kind, family, features))| {
                    make_candidate(
                        i as u16,
                        700 + i as u32,
                        (kind, family),
                        CandidateObservationRef::None,
                        ActionTarget::NONE,
                        features,
                        (1.0, 0.0, 1, 1),
                    )
                })
                .collect();
            // Isolate the innate drive response from the organism-specific exploration draw.
            let mut sensory = base.sensory().clone();
            sensory.channels.novelty_signal = NormalizedScalar::ZERO;
            let frame = PerceptionFrame::new(
                organism,
                tick,
                SensorProfile::PrivilegedAffordanceV1,
                sensory,
                base.body(),
                homeostasis,
                candidates,
                base.profile_provenance(),
                Vec::new(),
            )
            .unwrap();
            let result = support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &frame).unwrap().1;
            assert_eq!(result.selection.candidate_index, expected);
            discard_tick(&mut backend, &result);
            backend.remove_brain(handle).unwrap();
        }
    }

    fn assert_tick_identity(
        tick: &GpuClosedLoopTick,
        handle: GpuBrainHandle,
        frame: &PerceptionFrame,
        receipt_generation: u64,
    ) {
        let candidate = &frame.candidates()[usize::from(tick.selection.candidate_index)];
        assert_eq!(
            (
                tick.handle,
                tick.base_digest,
                tick.frame_digest,
                tick.compact_readback_bytes,
                tick.hardware_receipt_generation,
                tick.selection.confidence,
            ),
            (
                handle,
                frame.base_digest(),
                frame.frame_digest(),
                GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
                receipt_generation,
                candidate.sensor_confidence,
            )
        );
        assert!(
            tick.dispatch_generation != 0
                && tick.active_activation_side <= 1
                && tick.selection.logit.is_finite()
                && tick.selection.active_tiles > 0
                && tick.selection.active_synapses > 0
        );
    }

    #[test]
    fn mixed_n512_n1024_n2048_uses_one_submit_generation_kernel_set_and_input_order() {
        let mut backend = required_backend();
        let classes =
            [(BrainCapacityClass::n512(), 81), (BrainCapacityClass::n1024(), 82), (BrainCapacityClass::n2048(), 83)];
        let phenotypes = classes.map(|(cap, seed)| {
            phenotype_for_capacity_at_maturation(cap, seed, 0.35, SensorProfile::PrivilegedAffordanceV1)
        });
        let handles = std::array::from_fn::<_, 3, _>(|i| {
            backend.insert_brain(OrganismId(i as u64 + 1), phenotypes[i].clone()).unwrap()
        });
        let physiologies =
            std::array::from_fn::<_, 3, _>(|i| support::test_physiology(classes[i].1, &phenotypes[i]).unwrap());
        let frames = [
            perception_frame_for_profile_at_tick(1, 100, SensorProfile::PrivilegedAffordanceV1, true, 2),
            perception_frame_for_profile_at_tick(2, 100, SensorProfile::PrivilegedAffordanceV1, false, 1),
            perception_frame_for_profile_at_tick(3, 100, SensorProfile::PrivilegedAffordanceV1, true, 2),
        ];
        let order = [2_usize, 0, 1];
        let ordered_batch = order.map(|i| (handles[i], &phenotypes[i], &physiologies[i], &frames[i]));
        let bound_ticks = support::tick_chemistry_batch(&mut backend, &ordered_batch).unwrap();
        let ticks = bound_ticks.iter().map(|(_, tick)| tick).collect::<Vec<_>>();
        assert_eq!(ticks.len(), 3);
        assert_eq!(ticks.iter().map(|t| t.handle).collect::<Vec<_>>(), order.map(|i| handles[i]));
        assert!(ticks.iter().all(|t| {
            t.dispatch_generation == ticks[0].dispatch_generation
                && t.compact_readback_bytes == GPU_CLOSED_LOOP_TICK_READBACK_BYTES
        }));
        assert_eq!(
            (
                backend.last_compact_readback_bytes_for_test(),
                backend.completed_dispatch_count(),
                backend.perception_upload_count(),
                backend.completed_selection_count(),
            ),
            (3 * GPU_CLOSED_LOOP_TICK_READBACK_BYTES, 1, 3, 3)
        );
        for ((frame, tick), i) in bound_ticks.iter().zip(order) {
            assert_eq!(tick.handle.phenotype_hash(), phenotypes[i].phenotype_hash());
            assert_tick_identity(tick, handles[i], frame, backend.hardware_receipt().generation);
        }
    }

    #[test]
    fn removed_handle_is_stale_and_device_loss_is_fail_stop() {
        let mut backend = required_backend();
        let first_p = n512_phenotype(61);
        let first_phys = support::test_physiology(61, &first_p).unwrap();
        let first = backend.insert_brain(OrganismId(1), first_p.clone()).unwrap();
        let first_frame = perception_frame_for_profile_at_tick(1, 100, SensorProfile::PrivilegedAffordanceV1, true, 2);
        let first_tick =
            support::tick_with_receptors(&mut backend, first, &first_p, &first_phys, &first_frame).unwrap().1;
        assert_eq!(first_tick.active_activation_side, 1);
        discard_tick(&mut backend, &first_tick);
        backend.remove_brain(first).unwrap();
        assert_eq!(backend.remove_brain(first).unwrap_err(), ContractError::BrainOwnershipMismatch);
        let second_p = n512_phenotype(62);
        let second_phys = support::test_physiology(62, &second_p).unwrap();
        let second = backend.insert_brain(OrganismId(2), second_p.clone()).unwrap();
        assert_eq!(first.slot(), second.slot());
        assert_ne!(first.generation(), second.generation());
        assert_eq!(backend.tick_batch(&[(first, first_frame)]).unwrap_err(), ContractError::BrainOwnershipMismatch);
        assert_eq!((backend.completed_dispatch_count(), backend.perception_upload_count()), (1, 1));
        let second_frame = perception_frame_for_profile_at_tick(2, 101, SensorProfile::PrivilegedAffordanceV1, true, 2);
        assert_eq!(
            support::tick_with_receptors(&mut backend, second, &second_p, &second_phys, &second_frame)
                .unwrap()
                .1
                .active_activation_side,
            1
        );
        assert_device_loss_is_fail_stop();
    }

    fn assert_device_loss_is_fail_stop() {
        let mut backend = required_backend();
        let n512 = n512_phenotype(71);
        let n1024 = phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n1024(),
            72,
            0.35,
            SensorProfile::PrivilegedAffordanceV1,
        );
        let (phys_a, phys_b) =
            (support::test_physiology(71, &n512).unwrap(), support::test_physiology(72, &n1024).unwrap());
        let (handle_a, handle_b) = (
            backend.insert_brain(OrganismId(1), n512.clone()).unwrap(),
            backend.insert_brain(OrganismId(2), n1024.clone()).unwrap(),
        );
        backend.force_device_lost_after_next_submit_for_test();
        let frame_a = perception_frame_for_profile_at_tick(1, 100, SensorProfile::PrivilegedAffordanceV1, true, 2);
        let frame_b = perception_frame_for_profile_at_tick(2, 100, SensorProfile::PrivilegedAffordanceV1, true, 2);
        assert_eq!(
            support::tick_chemistry_batch(
                &mut backend,
                &[(handle_a, &n512, &phys_a, &frame_a), (handle_b, &n1024, &phys_b, &frame_b)]
            )
            .unwrap_err(),
            ContractError::NeuralBackendUnavailable
        );
        assert!(matches!(backend.state(), GpuBackendState::DeviceLost { .. }));
        assert_eq!((backend.completed_dispatch_count(), backend.completed_selection_count()), (0, 0));

        let uploads = backend.perception_upload_count();
        for (handle, org) in [(handle_a, 1), (handle_b, 2)] {
            let later = perception_frame_for_profile_at_tick(org, 101, SensorProfile::PrivilegedAffordanceV1, true, 2);
            assert_eq!(backend.tick_batch(&[(handle, later)]).unwrap_err(), ContractError::NeuralBackendUnavailable);
            assert_eq!(backend.remove_brain(handle).unwrap_err(), ContractError::NeuralBackendUnavailable);
        }
        assert_eq!((backend.perception_upload_count(), backend.completed_selection_count()), (uploads, 0));
    }
}

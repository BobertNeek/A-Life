mod runtime_core {
    use alife_core::{
        ActionCandidate, ActionKind, ActionTarget, BrainCapacityClass, CandidateActionFamily, CandidateFeatureVector,
        CandidateObservationRef, Confidence, DurationTicks, HomeostaticSnapshot, NormalizedScalar, OrganismId,
        PerceptionFrame, ScaffoldContractError, SensorProfile, Tick,
    };
    use alife_gpu_backend::{
        GpuBackendState, GpuBrainHandle, GpuClosedLoopBackend, GpuClosedLoopTick, GpuRuntimeProfile,
        GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
    };

    use crate::support::{n512_phenotype, perception_frame_for_profile_at_tick, phenotype_for_capacity_at_maturation};

    fn small_profile() -> GpuRuntimeProfile {
        crate::support::scaling::bounded_profile(128 * 1024 * 1024, 128 * 1024 * 1024, 8, 2)
    }

    fn required_backend() -> GpuClosedLoopBackend {
        GpuClosedLoopBackend::new_required(small_profile()).expect("local required GPU backend")
    }

    #[cfg(feature = "hot-shaders")]
    #[test]
    fn reload_preserves_resident_state_and_rejects_bad_shader_edits() {
        use std::{fs, path::Path};

        let mut backend = required_backend();
        let phenotype = n512_phenotype(61);
        let physiology = crate::support::test_physiology(61, &phenotype).unwrap();
        let handle = backend.insert_brain(OrganismId(61), phenotype.clone()).unwrap();
        let advance = |backend: &mut GpuClosedLoopBackend, tick| {
            let frame = perception_frame_for_profile_at_tick(61, tick, SensorProfile::PrivilegedAffordanceV1, true, 2);
            let (_, result) =
                crate::support::tick_with_receptors(backend, handle, &phenotype, &physiology, &frame).unwrap();
            discard_tick(backend, &result);
        };
        advance(&mut backend, 1);
        let initial = backend.snapshot_brain(handle, Tick(1)).unwrap().canonical_digest();
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let scratch = std::env::temp_dir().join(format!("alife-shader-reload-{}", std::process::id()));
        fs::create_dir(&scratch).unwrap();
        for entry in fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.path().extension().is_some_and(|ext| ext == "wgsl") {
                fs::copy(entry.path(), scratch.join(entry.file_name())).unwrap();
            }
        }
        let path = scratch.join("closed_loop_recurrent.wgsl");
        let source = fs::read_to_string(&path).unwrap();
        fs::write(&path, format!("{source}\n// Recompiled during a live session.\n")).unwrap();
        assert!(backend.reload_shaders_from_dir_if_changed(&scratch).unwrap());
        assert!(!backend.reload_shaders_from_dir_if_changed(&scratch).unwrap());
        let abi = scratch.join("closed_loop_abi.wgsl");
        let original = fs::read_to_string(&abi).unwrap();
        fs::write(&abi, format!("{original}\n// ABI edits require a rebuild.\n")).unwrap();
        assert!(backend.reload_shaders_from_dir_if_changed(&scratch).is_err());
        fs::write(&abi, original).unwrap();
        fs::write(&path, "invalid WGSL").unwrap();
        let rejected = backend.reload_shaders_from_dir_if_changed(&scratch);
        fs::remove_dir_all(scratch).unwrap();
        assert!(rejected.is_err());
        assert_eq!(backend.snapshot_brain(handle, Tick(1)).unwrap().canonical_digest(), initial);
        advance(&mut backend, 2);
    }

    fn discard_tick(backend: &mut GpuClosedLoopBackend, tick: &GpuClosedLoopTick) {
        let receipt = backend
            .discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity())
            .expect("non-learning runtime fixture explicitly discards staged eligibility");
        assert_eq!(
            receipt.discarded_staging_generation,
            tick.pending_eligibility.identity().staging_eligibility_generation()
        );
    }

    #[test]
    fn fresh_brain_prioritizes_cued_food_and_acute_danger() {
        let mut backend = required_backend();
        let capacity = BrainCapacityClass::n2048();
        let phenotype =
            phenotype_for_capacity_at_maturation(capacity, 0x5A7E_0003, 1.0, SensorProfile::PrivilegedAffordanceV1);
        let physiology = crate::support::test_physiology(0x5A7E_0003, &phenotype).unwrap();
        for (case, hunger, pain, expected) in [(0_u64, 0.98, 0.0, 2_u16), (1_u64, 0.0, 0.98, 3_u16)] {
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
            let homeostasis =
                HomeostaticSnapshot::new(tick, drives, HomeostaticSnapshot::baseline(tick).hormones).unwrap();
            let mut food = CandidateFeatureVector::zero();
            food.0[15] = 0.8;
            let specs = [
                (ActionKind::Idle, CandidateActionFamily::Idle, CandidateFeatureVector::zero()),
                (ActionKind::Move, CandidateActionFamily::Approach, food),
                (ActionKind::Interact, CandidateActionFamily::Ingest, food),
                (ActionKind::Move, CandidateActionFamily::Avoid, {
                    let mut hazard = CandidateFeatureVector::zero();
                    // Avoidance uses contact chemistry or, at a distance, observed bearing.
                    hazard.0[15] = -0.8;
                    hazard.0[18] = 1.0;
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
            let (frame, recall) = crate::support::empty_recall(&frame);
            let memory = backend.prepare_memory_context_upload(handle, &frame, &recall).unwrap();
            let memory =
                crate::support::bind_chemistry_receptor_effects(memory, &phenotype, &physiology, tick).unwrap();
            let input = alife_gpu_backend::GpuClosedLoopMemoryTickInput::try_new(handle, &frame, &memory).unwrap();
            let batch = alife_gpu_backend::GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
            let result = backend.tick_memory_batch(&batch).unwrap().remove(0);
            assert_eq!(result.selection.candidate_index, expected);
            discard_tick(&mut backend, &result);
            backend.remove_brain(handle).unwrap();
        }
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
        assert_eq!(tick.compact_readback_bytes, GPU_CLOSED_LOOP_TICK_READBACK_BYTES);
        assert_eq!(tick.hardware_receipt_generation, receipt_generation);
        assert_ne!(tick.dispatch_generation, 0);
        assert!(tick.active_activation_side <= 1);
        let candidate = &frame.candidates()[usize::from(tick.selection.candidate_index)];
        assert_eq!(tick.selection.confidence, candidate.sensor_confidence);
        assert!(tick.selection.logit.is_finite());
        assert!(tick.selection.active_tiles > 0);
        assert!(tick.selection.active_synapses > 0);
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
            backend.insert_brain(OrganismId(1), phenotypes[0].clone()).unwrap(),
            backend.insert_brain(OrganismId(2), phenotypes[1].clone()).unwrap(),
            backend.insert_brain(OrganismId(3), phenotypes[2].clone()).unwrap(),
        ];
        let physiologies = [
            crate::support::test_physiology(81, &phenotypes[0]).unwrap(),
            crate::support::test_physiology(82, &phenotypes[1]).unwrap(),
            crate::support::test_physiology(83, &phenotypes[2]).unwrap(),
        ];
        let frames = [
            perception_frame_for_profile_at_tick(1, 100, SensorProfile::PrivilegedAffordanceV1, true, 2),
            perception_frame_for_profile_at_tick(2, 100, SensorProfile::PrivilegedAffordanceV1, false, 1),
            perception_frame_for_profile_at_tick(3, 100, SensorProfile::PrivilegedAffordanceV1, true, 2),
        ];
        let order = [2_usize, 0, 1];
        let ordered_batch =
            order.map(|index| (handles[index], &phenotypes[index], &physiologies[index], &frames[index]));
        let bound_ticks = crate::support::tick_chemistry_batch(&mut backend, &ordered_batch).unwrap();
        let ticks = bound_ticks.iter().map(|(_, tick)| tick).collect::<Vec<_>>();
        assert_eq!(ticks.len(), 3);
        assert_eq!(ticks.iter().map(|tick| tick.handle).collect::<Vec<_>>(), order.map(|index| handles[index]));
        assert!(ticks.iter().all(|tick| tick.dispatch_generation == ticks[0].dispatch_generation));
        assert!(ticks.iter().all(|tick| tick.compact_readback_bytes == GPU_CLOSED_LOOP_TICK_READBACK_BYTES));
        assert_eq!(backend.last_compact_readback_bytes_for_test(), 3 * GPU_CLOSED_LOOP_TICK_READBACK_BYTES);
        assert_eq!(backend.completed_dispatch_count(), 1);
        assert_eq!(backend.perception_upload_count(), 3);
        assert_eq!(backend.completed_selection_count(), 3);
        for ((frame, tick), index) in bound_ticks.iter().zip(order) {
            assert_eq!(tick.handle.phenotype_hash(), phenotypes[index].phenotype_hash());
            assert_tick_identity(tick, handles[index], frame, backend.hardware_receipt().generation);
        }
    }

    #[test]
    fn removed_handle_is_stale_and_device_loss_is_fail_stop() {
        let mut backend = required_backend();
        let first_phenotype = n512_phenotype(61);
        let first_physiology = crate::support::test_physiology(61, &first_phenotype).unwrap();
        let first = backend.insert_brain(OrganismId(1), first_phenotype.clone()).unwrap();
        let first_frame = perception_frame_for_profile_at_tick(1, 100, SensorProfile::PrivilegedAffordanceV1, true, 2);
        let first_tick =
            crate::support::tick_with_receptors(&mut backend, first, &first_phenotype, &first_physiology, &first_frame)
                .unwrap()
                .1;
        assert_eq!(first_tick.active_activation_side, 1);
        discard_tick(&mut backend, &first_tick);
        backend.remove_brain(first).unwrap();
        assert_eq!(backend.remove_brain(first).unwrap_err(), ScaffoldContractError::BrainOwnershipMismatch);
        let second_phenotype = n512_phenotype(62);
        let second_physiology = crate::support::test_physiology(62, &second_phenotype).unwrap();
        let second = backend.insert_brain(OrganismId(2), second_phenotype.clone()).unwrap();
        assert_eq!(first.slot(), second.slot());
        assert_ne!(first.generation(), second.generation());
        let frame = perception_frame_for_profile_at_tick(1, 100, SensorProfile::PrivilegedAffordanceV1, true, 2);
        assert_eq!(backend.tick_batch(&[(first, frame)]).unwrap_err(), ScaffoldContractError::BrainOwnershipMismatch);
        assert_eq!(backend.completed_dispatch_count(), 1);
        assert_eq!(backend.perception_upload_count(), 1);
        let second_frame = perception_frame_for_profile_at_tick(2, 101, SensorProfile::PrivilegedAffordanceV1, true, 2);
        let second_tick = crate::support::tick_with_receptors(
            &mut backend,
            second,
            &second_phenotype,
            &second_physiology,
            &second_frame,
        )
        .unwrap()
        .1;
        assert_eq!(second_tick.active_activation_side, 1);

        assert_device_loss_is_fail_stop();
    }
    fn assert_device_loss_is_fail_stop() {
        let mut backend = required_backend();
        let n512 = n512_phenotype(71);
        let n512_physiology = crate::support::test_physiology(71, &n512).unwrap();
        let handle_a = backend.insert_brain(OrganismId(1), n512.clone()).unwrap();
        let n1024 = phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n1024(),
            72,
            0.35,
            SensorProfile::PrivilegedAffordanceV1,
        );
        let n1024_physiology = crate::support::test_physiology(72, &n1024).unwrap();
        let handle_b = backend.insert_brain(OrganismId(2), n1024.clone()).unwrap();
        backend.force_device_lost_after_next_submit_for_test();
        let frame_a = perception_frame_for_profile_at_tick(1, 100, SensorProfile::PrivilegedAffordanceV1, true, 2);
        let frame_b = perception_frame_for_profile_at_tick(2, 100, SensorProfile::PrivilegedAffordanceV1, true, 2);
        assert_eq!(
            crate::support::tick_chemistry_batch(
                &mut backend,
                &[(handle_a, &n512, &n512_physiology, &frame_a), (handle_b, &n1024, &n1024_physiology, &frame_b),],
            )
            .unwrap_err(),
            ScaffoldContractError::NeuralBackendUnavailable
        );
        assert!(matches!(backend.state(), GpuBackendState::DeviceLost { .. }));
        assert_eq!(backend.completed_dispatch_count(), 0);
        assert_eq!(backend.completed_selection_count(), 0);

        let later_a = perception_frame_for_profile_at_tick(1, 101, SensorProfile::PrivilegedAffordanceV1, true, 2);
        let later_b = perception_frame_for_profile_at_tick(2, 101, SensorProfile::PrivilegedAffordanceV1, true, 2);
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
        assert_eq!(backend.remove_brain(handle_a).unwrap_err(), ScaffoldContractError::NeuralBackendUnavailable);
        assert_eq!(backend.remove_brain(handle_b).unwrap_err(), ScaffoldContractError::NeuralBackendUnavailable);
    }
}

mod activity_and_admission {
    use crate::support;
    use crate::support::scaling::{bounded_profile, finalized_memory_frame, populated};
    use alife_core::{BrainCapacityClass, OrganismId, SensorProfile};
    use alife_gpu_backend::{GpuActivityRestoreInput, GpuClassBucketPlan};

    #[cfg(feature = "gpu-tests")]
    #[test]
    fn runtime_uses_prior_gpu_timestamps_and_debits_exact_atp_once() {
        let phenotype = support::phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n512(),
            4_509,
            0.35,
            SensorProfile::GroundedObjectSlotsV1,
        );
        let mut brain = support::GpuTestBrain::from_phenotype(OrganismId(1), phenotype).unwrap();
        let initial = brain.backend.snapshot_activity_state(brain.handle).unwrap();
        for invalid in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
            assert!(brain.backend.bind_world_brain_atp_tick(brain.handle, 500, invalid).is_err());
            assert_eq!(brain.backend.snapshot_activity_state(brain.handle).unwrap(), initial);
        }
        let first_world_atp = brain.backend.bind_world_brain_atp_tick(brain.handle, 500, 0.75).unwrap();
        assert_eq!(first_world_atp, 49_151);
        assert!(brain.backend.next_bounded_activity_is_affordable(brain.handle).unwrap());
        assert_eq!(brain.backend.bind_world_brain_atp_tick(brain.handle, 500, 1.0), Ok(first_world_atp));
        // Restoring an exact pre-dispatch boundary must preserve the bound cursor
        // and budget; a duplicate bind after restore still cannot refill it.
        let bound = brain.backend.snapshot_activity_state(brain.handle).unwrap();
        brain
            .backend
            .restore_activity_state(
                brain.handle,
                GpuActivityRestoreInput {
                    next_sequence_cursor: bound.next_sequence_cursor,
                    checkpoint_tick: 500,
                    next_completed_gpu_time_ns: bound.next_completed_gpu_time_ns,
                    brain_atp_q16: bound.brain_atp_q16,
                    last_world_atp_tick: bound.last_world_atp_tick,
                    record: None,
                },
            )
            .unwrap();
        assert_eq!(brain.backend.snapshot_activity_state(brain.handle).unwrap(), bound);
        assert_eq!(brain.backend.bind_world_brain_atp_tick(brain.handle, 500, 1.0).unwrap(), first_world_atp);
        let first_frame =
            support::perception_frame_for_profile_at_tick(1, 500, SensorProfile::GroundedObjectSlotsV1, true, 2);
        let first = brain.tick(&first_frame).unwrap();
        assert_eq!(first.throttle.level, alife_core::NeuralThrottleLevel::Reduced);
        assert_eq!(first.work.atp_debit_q16, 0);
        assert_eq!(brain.backend.bind_world_brain_atp_tick(brain.handle, 500, 1.0).unwrap(), first.work.atp_after_q16);
        let before_rejected_tick = brain.backend.snapshot_activity_state(brain.handle).unwrap();
        for invalid_tick in [499, 502] {
            assert!(brain.backend.bind_world_brain_atp_tick(brain.handle, invalid_tick, 1.0).is_err());
            assert_eq!(brain.backend.snapshot_activity_state(brain.handle).unwrap(), before_rejected_tick);
        }
        assert_eq!(first.pressure.source_dispatch_generation, 0);
        assert_eq!(first.pressure.completed_gpu_time_ns, 0);
        assert_eq!(first.work.atp_before_q16, first_world_atp);
        assert_eq!(first.work.atp_after_q16, first.work.atp_before_q16);
        brain.backend.discard_pending_eligibility(first.handle, first.pending_eligibility.identity()).unwrap();
        let second_world_atp = brain.backend.bind_world_brain_atp_tick(brain.handle, 501, 0.5).unwrap();
        assert_eq!(second_world_atp, 32_767);

        let second_frame =
            support::perception_frame_for_profile_at_tick(1, 501, SensorProfile::GroundedObjectSlotsV1, true, 2);
        let second = brain.tick(&second_frame).unwrap();
        assert_eq!(second.pressure.source_dispatch_generation, first.dispatch_generation);
        assert_eq!(second.pressure.source_frame_digest, first.frame_digest.0);
        assert!(second.pressure.completed_gpu_time_ns > 0);
        assert_eq!(second.throttle.level, alife_core::NeuralThrottleLevel::Reduced);
        assert_eq!(second.work.atp_before_q16, second_world_atp);
        assert_eq!(second.work.atp_debit_q16, 0);
        assert_eq!(brain.backend.brain_atp_q16(brain.handle).unwrap(), second.work.atp_after_q16);
        brain.backend.discard_pending_eligibility(second.handle, second.pending_eligibility.identity()).unwrap();
        assert_eq!(brain.backend.bind_world_brain_atp_tick(brain.handle, 502, 0.0).unwrap(), 0);
        assert!(brain.backend.next_bounded_activity_is_affordable(brain.handle).unwrap());
        assert_admission_budget_and_reclaim();
    }

    fn assert_admission_budget_and_reclaim() {
        use alife_gpu_backend::{GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput};

        let phenotype = populated(BrainCapacityClass::n512(), 4_412, SensorProfile::GroundedObjectSlotsV1);
        let slot_bytes = GpuClassBucketPlan::for_phenotype(&phenotype)
            .unwrap()
            .slot_allocation_receipt()
            .unwrap()
            .logical_slot_commit_bytes;
        let profile = bounded_profile(slot_bytes * 2, 512 * 1024 * 1024, 2, 2);
        let mut backend = GpuClosedLoopBackend::new_required(profile).unwrap();
        let physiology = support::test_physiology(4_412, &phenotype).unwrap();
        let a = backend.insert_brain(OrganismId(1), phenotype.clone()).unwrap();
        let b = backend.insert_brain(OrganismId(2), phenotype.clone()).unwrap();
        assert_eq!(backend.admission_receipt().last_event.expect("retained-slot admission event").event_kind_raw, 2);
        assert!(backend.insert_brain(OrganismId(3), phenotype.clone()).is_err());

        let (stale_frame, stale_recall) = finalized_memory_frame(1, 101);
        let stale_upload = backend.prepare_memory_context_upload(a, &stale_frame, &stale_recall).unwrap();
        let stale_upload =
            support::bind_chemistry_receptor_effects(stale_upload, &phenotype, &physiology, stale_frame.tick())
                .unwrap();
        let (live_frame, live_recall) = finalized_memory_frame(2, 101);
        let live_upload = backend.prepare_memory_context_upload(b, &live_frame, &live_recall).unwrap();
        let live_upload =
            support::bind_chemistry_receptor_effects(live_upload, &phenotype, &physiology, live_frame.tick()).unwrap();

        let before_release = backend.admission_receipt().clone();
        backend.remove_brain(a).unwrap();
        let after_release = backend.admission_receipt().clone();
        assert_eq!(before_release.logical_committed_bytes - after_release.logical_committed_bytes, slot_bytes);
        assert_eq!(before_release.physical_allocated_bytes, after_release.physical_allocated_bytes);
        assert_eq!(
            after_release.physical_unused_retained_bytes,
            before_release.physical_unused_retained_bytes + slot_bytes
        );
        let release = after_release.last_event.unwrap();
        assert_eq!(release.event_kind_raw, 3);
        assert_eq!(release.logical_committed_before_bytes, before_release.logical_committed_bytes);
        assert_eq!(release.logical_committed_after_bytes, after_release.logical_committed_bytes);
        assert_eq!(release.physical_allocated_before_bytes, release.physical_allocated_after_bytes);
        assert_eq!(after_release.live_brains, 1);

        let stale = GpuClosedLoopMemoryBatchInput::try_new(vec![GpuClosedLoopMemoryTickInput::try_new(
            a,
            &stale_frame,
            &stale_upload,
        )
        .unwrap()])
        .unwrap();
        assert!(backend.tick_memory_batch(&stale).is_err());

        let live = GpuClosedLoopMemoryBatchInput::try_new(vec![GpuClosedLoopMemoryTickInput::try_new(
            b,
            &live_frame,
            &live_upload,
        )
        .unwrap()])
        .unwrap();
        let tick = backend.tick_memory_batch(&live).unwrap().remove(0);
        backend.discard_pending_eligibility(b, tick.pending_eligibility.identity()).unwrap();
    }
}

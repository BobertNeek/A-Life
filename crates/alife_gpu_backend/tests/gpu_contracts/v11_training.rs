mod v11 {
    #![cfg(feature = "gpu-tests")]

    use crate::support;

    use alife_core::sleep::SleepReplayEvidence;
    use alife_core::{
        BrainCapacityClass, CandidateActionFamily, CoactivationEvidence, CompiledSynapseKind, DendriticBranch,
        DendriticBranchSet, DendriticInputRef, OrganismId, SensorProfile, StructuralPlasticityConfig,
        StructuralPlasticityState,
    };
    use alife_gpu_backend::{GpuClosedLoopBackend, GpuClosedLoopTick, GpuRuntimeProfile, GpuV11MutableStateProbe};

    fn discard(
        backend: &mut GpuClosedLoopBackend,
        tick: &GpuClosedLoopTick,
    ) -> Result<(), alife_core::ScaffoldContractError> {
        backend.discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity()).map(|_| ())
    }

    fn prune_config(max_regions: u16) -> StructuralPlasticityConfig {
        StructuralPlasticityConfig {
            max_candidates_per_region: 8,
            max_regions,
            max_accepted_per_phase: 1,
            max_structural_edges: 1,
            min_candidate_score: 2,
            prune_score_below: 10,
        }
    }

    #[test]
    fn checkpoint_restores_live_kv_while_rewiring_preserves_learning() {
        let phenotype = support::phenotype_for_capacity_at_maturation(
            BrainCapacityClass::n2048(),
            83,
            0.35,
            SensorProfile::PrivilegedAffordanceV1,
        );
        let mut backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
        let handle = backend.insert_brain(OrganismId(1), phenotype.clone()).unwrap();
        let mut seeded = backend.checkpoint_v11(handle).unwrap();
        seeded.vnext_config.kv_scratchpad_enabled = true;
        seeded.vnext_config.kv_decay = 0.5;
        seeded.vnext_kv_scratchpad = vec![0.125; alife_core::VNEXT_KV_LEN];
        backend.restore_v11(handle, seeded.clone()).unwrap();
        assert_eq!(backend.checkpoint_live_topology(handle).unwrap().v11_checkpoint, seeded);
        let physiology = support::test_physiology(83, &phenotype).unwrap();
        let frame =
            support::perception_frame_for_profile_at_tick(1, 77, SensorProfile::PrivilegedAffordanceV1, true, 2);
        let (_, tick) = support::tick_chemistry_batch(&mut backend, &[(handle, &phenotype, &physiology, &frame)])
            .unwrap()
            .pop()
            .unwrap();
        discard(&mut backend, &tick).unwrap();
        let after = backend.checkpoint_live_topology(handle).unwrap();
        assert_ne!(after.v11_checkpoint.vnext_kv_scratchpad, seeded.vnext_kv_scratchpad);
        assert_eq!(backend.checkpoint_v11(handle).unwrap(), after.v11_checkpoint);
        assert!(after.v11_checkpoint.vnext_kv_scratchpad.iter().any(|&v| v != 0.));
        let time = alife_core::Tick::new(78);
        #[cfg(feature = "training-rollout")]
        {
            let single = backend.capture_training_state(handle, time).unwrap();
            let batch = backend.capture_training_states(&[(handle, time)]).unwrap();
            assert_eq!(single.v11, after.v11_checkpoint);
            assert_eq!(batch[0].v11, after.v11_checkpoint);
        }
        let original_authority = backend.compact_checkpoint_authority(handle).unwrap();
        let mut pending = backend.submit_exact_population_capture(time, 1, &[handle]).unwrap();
        backend.set_v11_dendritic_branches(handle, DendriticBranchSet::default()).unwrap();
        backend.apply_v11_structural_phase(handle, &[]).unwrap();
        assert_eq!(
            backend.checkpoint_v11(handle).unwrap().vnext_kv_scratchpad,
            after.v11_checkpoint.vnext_kv_scratchpad
        );
        seeded.vnext_kv_scratchpad.clear();
        backend.restore_v11(handle, seeded).unwrap();
        assert_eq!(backend.checkpoint_v11(handle).unwrap().vnext_kv_scratchpad, vec![0.; alife_core::VNEXT_KV_LEN]);
        // The bulk snapshot must retain the original matrix and wiring even
        // after a rewire and a restore have changed the current resident.
        use alife_gpu_backend::GpuExactPopulationCapturePollV1;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let capture = loop {
            match backend.poll_exact_population_capture(&mut pending).unwrap() {
                GpuExactPopulationCapturePollV1::Ready(cut) => break cut,
                GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(1))
                }
                _ => panic!("could not recover the captured K/V matrix"),
            }
        };
        let (from_save, _) = alife_gpu_backend::decode_exact_population_capture_row(
            &capture.rows()[0],
            time,
            &BrainCapacityClass::n2048(),
        )
        .unwrap();
        assert_eq!(from_save, after);
        assert_eq!(capture.rows()[0].compact_checkpoint_authority().unwrap(), original_authority);
        assert!(backend.validate_compact_checkpoint_authority(handle, &original_authority).is_err());
        backend.restore_live_topology_checkpoint(handle, &from_save).unwrap();
        assert_eq!(backend.checkpoint_live_topology(handle).unwrap(), after);
        let restored_authority = backend.compact_checkpoint_authority(handle).unwrap();
        assert_ne!(restored_authority, original_authority);
        assert!(original_authority.matches_published_cut(restored_authority));
        assert!(backend.validate_compact_checkpoint_authority(handle, &original_authority).is_err());
    }

    #[test]
    fn normal_tick_joins_dendrites_growth_pruning_and_bounded_work() {
        let phenotype = support::controlled_sensory_n512_phenotype();
        let motor_start = phenotype.candidate_decoder().motor_start();
        let inspect_family = phenotype
            .candidate_decoder()
            .families()
            .iter()
            .find(|family| family.family() == CandidateActionFamily::Inspect)
            .expect("controlled phenotype has an Inspect decoder family");
        let structural_target = phenotype.synapses()[inspect_family.decoder_synapse_start() as usize].source();
        let recurrent_count =
            phenotype.synapses().iter().filter(|synapse| synapse.kind() == CompiledSynapseKind::Recurrent).count()
                as u32;
        let inspect_decoder_local = inspect_family
            .decoder_synapse_start()
            .checked_sub(recurrent_count)
            .expect("Inspect family is in the decoder span");
        let structural_route = phenotype
            .projections()
            .iter()
            .map(|projection| projection.route_index())
            .find(|route| *route > 0 && *route < 16)
            .expect("controlled phenotype has a nonzero bounded route");
        let source = motor_start + 1;
        assert!(source < phenotype.neuron_count());
        let branches = DendriticBranchSet::new(
            (0..usize::from(phenotype.candidate_decoder().motor_width()))
                .map(|index| {
                    let target = motor_start + index as u32;
                    let second_source = if target + 1 < phenotype.neuron_count() { target + 1 } else { target };
                    DendriticBranch::new(
                        target,
                        -1.0,
                        6.0,
                        vec![
                            DendriticInputRef::new(target, 1.0).unwrap(),
                            DendriticInputRef::new(second_source, 1.0).unwrap(),
                        ],
                    )
                    .unwrap()
                })
                .collect(),
        )
        .unwrap();

        let mut backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
        let physiology = support::test_physiology(1, &phenotype).unwrap();
        let control = backend.insert_brain(OrganismId(1), phenotype.clone()).unwrap();
        let branch_subject = backend.insert_brain(OrganismId(2), phenotype.clone()).unwrap();
        let growth_subject = backend.insert_brain(OrganismId(3), phenotype.clone()).unwrap();
        let prune_subject = backend.insert_brain(OrganismId(4), phenotype.clone()).unwrap();
        let fresh_checkpoint = backend.checkpoint_v11(control).unwrap();
        assert!(!fresh_checkpoint.dendritic_branches.is_empty());
        backend.set_v11_dendritic_branches(control, DendriticBranchSet::default()).unwrap();

        let tick_batch = |backend: &mut GpuClosedLoopBackend, tick| {
            let handles = [control, branch_subject, growth_subject, prune_subject];
            let frames = handles.map(|handle| {
                support::perception_frame_for_profile_at_tick(
                    handle.organism_id().raw(),
                    tick,
                    SensorProfile::PrivilegedAffordanceV1,
                    true,
                    2,
                )
            });
            let rows = std::array::from_fn::<_, 4, _>(|i| (handles[i], &phenotype, &physiology, &frames[i]));
            support::tick_chemistry_batch(backend, &rows).unwrap().into_iter().unzip::<_, _, Vec<_>, Vec<_>>()
        };

        let (_, baseline_ticks) = tick_batch(&mut backend, 77);
        for tick in &baseline_ticks {
            discard(&mut backend, tick).unwrap();
        }

        backend.set_v11_dendritic_branches(growth_subject, branches.clone()).unwrap();
        backend.set_v11_dendritic_branches(prune_subject, branches).unwrap();
        let (branch_frames, branch_ticks) = tick_batch(&mut backend, 78);
        assert_ne!(branch_ticks[0].selection.logit.to_bits(), branch_ticks[1].selection.logit.to_bits());
        assert!(branch_ticks[1].v11_work.dendritic.branches_evaluated > 0);
        assert!(branch_ticks[1].v11_work.dendritic.inputs_evaluated >= 2);
        assert!(branch_ticks[1].v11_work.dendritic.gated_branches > 0);
        assert_eq!(
            branch_frames[1].candidates()[branch_ticks[1].selection.candidate_index as usize].family,
            CandidateActionFamily::Inspect
        );
        for tick in &branch_ticks {
            discard(&mut backend, tick).unwrap();
        }

        for handle in [growth_subject, prune_subject] {
            let mut checkpoint = backend.checkpoint_v11(handle).unwrap();
            checkpoint.structural =
                StructuralPlasticityState::new(phenotype.neuron_count(), prune_config(structural_route + 1)).unwrap();
            backend.restore_v11(handle, checkpoint).unwrap();
        }

        let evidence = CoactivationEvidence {
            region: structural_route,
            source,
            target: structural_target,
            coactivation: 100,
            eligibility: 0,
            concept_gap_support: 0,
        };
        let learned_state = GpuV11MutableStateProbe {
            lifetime_weight_banks: [0.125_f32.to_bits(), (-0.25_f32).to_bits()],
            fast_weight_banks: [0.375_f32.to_bits(), (-0.5_f32).to_bits()],
            decoder_eligibility_banks: [0.625_f32.to_bits(), (-0.75_f32).to_bits()],
            activation_sides: [0.875_f32.to_bits(), (-1.0_f32).to_bits()],
        };
        let subjects = [growth_subject, prune_subject].map(|handle| {
            let original =
                backend.read_v11_mutable_state_for_test(handle, inspect_decoder_local, structural_target).unwrap();
            backend
                .seed_v11_mutable_state_for_test(handle, inspect_decoder_local, structural_target, learned_state)
                .unwrap();
            (handle, original.decoder_eligibility_banks)
        });
        let rollback_checkpoint = backend.checkpoint_v11(growth_subject).unwrap();
        let invalid_evidence = CoactivationEvidence { target: phenotype.neuron_count(), ..evidence };
        assert!(backend.apply_v11_structural_phase(growth_subject, &[invalid_evidence]).is_err());
        assert_eq!(backend.checkpoint_v11(growth_subject).unwrap(), rollback_checkpoint);
        assert_eq!(
            backend.read_v11_mutable_state_for_test(growth_subject, inspect_decoder_local, structural_target).unwrap(),
            learned_state
        );
        let growth_work = backend.apply_v11_structural_phase(growth_subject, &[evidence]).unwrap();
        assert_eq!(growth_work.structural.accepted_edges, 1);
        assert!(growth_work.structural.candidate_comparisons <= 8);
        assert!(growth_work.structural.active_edges > 0);
        let growth_checkpoint = backend.checkpoint_v11(growth_subject).unwrap();
        assert_eq!(growth_checkpoint.sparse_spans[0].edges[0].route, u32::from(structural_route));
        let topology_readback_before = backend.mutable_slot_readback_metrics();
        let growth_live_topology = backend.checkpoint_live_topology(growth_subject).unwrap();
        let topology_readback_after = backend.mutable_slot_readback_metrics();
        assert_eq!(
            topology_readback_after.calls - topology_readback_before.calls,
            1,
            "live topology capture must batch immutable plan and weight ranges into one readback"
        );
        assert!(topology_readback_after.bytes > topology_readback_before.bytes);
        let mut tampered_topology = growth_live_topology.clone();
        tampered_topology.canonical_digest[0] ^= 1;
        assert!(tampered_topology.validate_for_capacity(&BrainCapacityClass::n512()).is_err());
        assert_eq!(growth_live_topology.total_synapse_count, phenotype.budgets().global.total_synapses + 1);
        assert_eq!(growth_live_topology.recurrent_synapse_count, phenotype.budgets().global.recurrent_synapses + 1);
        assert_eq!(
            backend.read_v11_mutable_state_for_test(growth_subject, inspect_decoder_local, structural_target).unwrap(),
            learned_state
        );

        let _ = backend.apply_v11_structural_phase(prune_subject, &[evidence]).unwrap();
        let mut prune_checkpoint = backend.checkpoint_v11(prune_subject).unwrap();
        prune_checkpoint.structural.record_edge_support(source, structural_target, 0).unwrap();
        backend.restore_v11(prune_subject, prune_checkpoint).unwrap();
        let prune_work = backend.apply_v11_structural_phase(prune_subject, &[]).unwrap();
        assert_eq!(prune_work.structural.pruned_edges, 1);
        assert_eq!(prune_work.structural.active_edges, 0);
        let pruned_live_topology = backend.checkpoint_live_topology(prune_subject).unwrap();
        assert_eq!(pruned_live_topology.total_synapse_count, phenotype.budgets().global.total_synapses);
        assert_eq!(pruned_live_topology.recurrent_synapse_count, phenotype.budgets().global.recurrent_synapses);
        assert_eq!(
            backend.read_v11_mutable_state_for_test(prune_subject, inspect_decoder_local, structural_target).unwrap(),
            learned_state
        );
        // Both decisions were discarded. The nonzero trace probes above test remapping,
        // but a live tick requires a sealed replay event for nonzero eligibility.
        for (handle, decoder_eligibility_banks) in subjects {
            let state = GpuV11MutableStateProbe { decoder_eligibility_banks, ..learned_state };
            backend.seed_v11_mutable_state_for_test(handle, inspect_decoder_local, structural_target, state).unwrap();
        }
        let replay = backend.build_sleep_replay_batch(prune_subject).unwrap();
        let evidence = SleepReplayEvidence::new(replay, Vec::new()).unwrap();
        backend.apply_v11_sleep_structural_phase(prune_subject, &evidence).unwrap();

        let (structural_frames, structural_ticks) = tick_batch(&mut backend, 79);
        assert_ne!(structural_ticks[2].selection.logit.to_bits(), structural_ticks[3].selection.logit.to_bits());
        assert!(structural_ticks[2].v11_work.dendritic.work_units > 0);
        assert!(structural_ticks[2].v11_work.dendritic.gated_branches > 0);
        assert!(structural_ticks[2].v11_work.cognitive.structural_ops > 0);
        assert!(structural_ticks[2].v11_work.structural.active_edges > 0);
        assert_eq!(structural_ticks[3].v11_work.structural.active_edges, 0);
        assert_eq!(
            structural_frames[2].candidates()[structural_ticks[2].selection.candidate_index as usize].family,
            CandidateActionFamily::Inspect
        );
        for tick in &structural_ticks {
            discard(&mut backend, tick).unwrap();
        }
    }
}

/// Real-GPU batch-versus-single state-capture checks.
#[cfg(all(feature = "training-rollout", feature = "gpu-tests"))]
mod training_capture {
    use crate::support;
    use alife_core::{OrganismId, SensorProfile, Tick};
    use alife_gpu_backend::training_rollout::GpuTrainingStateSnapshot;
    use alife_gpu_backend::{
        GpuActivityRuntimeSnapshot, GpuBrainHandle, GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput,
        GpuClosedLoopMemoryTickInput, GpuRuntimeProfile, GpuTrainingSamplingConfig,
    };

    fn capture_boundary(
        backend: &mut GpuClosedLoopBackend,
        handles: &[GpuBrainHandle],
        tick: Tick,
    ) -> (Vec<GpuTrainingStateSnapshot>, Vec<GpuActivityRuntimeSnapshot>) {
        let requests = handles.iter().map(|h| (*h, tick)).collect::<Vec<_>>();
        let before_maps = backend.mutable_slot_readback_metrics();
        let before_capture = backend.training_capture_metrics();
        let batch = backend.capture_training_states(&requests).unwrap();
        let batch_maps = backend.mutable_slot_readback_metrics().calls - before_maps.calls;
        assert!(batch_maps > 0 && batch_maps < handles.len() as u64);
        assert_eq!(
            backend.training_capture_metrics().readback_submissions - before_capture.readback_submissions,
            batch_maps
        );
        let singles = requests.iter().map(|(h, t)| backend.capture_training_state(*h, *t).unwrap()).collect::<Vec<_>>();
        assert_eq!(batch, singles);
        let activity = handles.iter().map(|h| backend.snapshot_activity_state(*h).unwrap()).collect();
        (batch, activity)
    }

    #[test]
    #[ignore = "requires GPU hardware"]
    fn fifty_row_pre_post_capture_matches_single_and_preserves_private_order() {
        let mut backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
        let tick = Tick::new(42);
        let phenotypes = (1..=50).map(support::n512_phenotype).collect::<Vec<_>>();
        let handles = phenotypes
            .iter()
            .enumerate()
            .map(|(i, p)| backend.insert_brain(OrganismId(i as u64 + 1), p.clone()).unwrap())
            .collect::<Vec<_>>();
        let requests = handles.iter().map(|h| (*h, tick)).collect::<Vec<_>>();
        let (mut before, mut before_activity) = capture_boundary(&mut backend, &handles, tick);
        assert_eq!(backend.completed_dispatch_count(), 0);
        for ((state, activity), handle) in before.iter().zip(&before_activity).zip(&handles) {
            assert_eq!(state.handle, *handle);
            assert_eq!(state.logical_dispatch_generation, 1);
            assert_eq!(activity.next_sequence_cursor, 1);
            assert!(activity.pressure.is_none());
            assert!(activity.throttle.is_none());
            assert!(activity.work.is_none());
            assert!(backend.pending_eligibility(*handle).unwrap().is_none());
        }
        assert_eq!(backend.training_capture_metrics().captured_rows, 50);
        assert!(backend.training_capture_metrics().readback_submissions > 0);

        // The complete capability inventory is checked before even a valid prefix
        // can submit, including duplicate owners, foreign handles and mixed labels.
        let mut foreign = backend.new_staging_like_live().unwrap();
        let foreign_handle = foreign.insert_brain(OrganismId(999), phenotypes[0].clone()).unwrap();
        let stale = backend.insert_brain(OrganismId(1000), phenotypes[0].clone()).unwrap();
        backend.remove_brain(stale).unwrap();
        for invalid in [
            vec![requests[0], requests[0]],
            vec![requests[0], (foreign_handle, tick)],
            vec![requests[0], (stale, tick)],
            vec![requests[0], (handles[1], Tick::new(43))],
        ] {
            let maps = backend.mutable_slot_readback_metrics().calls;
            assert!(backend.capture_training_states(&invalid).is_err());
            assert_eq!(backend.mutable_slot_readback_metrics().calls, maps);
        }
        for round in 0..2 {
            let tick = Tick::new(42 + round);
            if round > 0 {
                // Discarding pending eligibility changes mutable state. The next
                // replay boundary must be captured after that explicit operation.
                (before, before_activity) = capture_boundary(&mut backend, &handles, tick);
            }
            let mut frames = Vec::new();
            let mut uploads = Vec::new();
            for (i, (handle, phenotype)) in handles.iter().zip(&phenotypes).enumerate() {
                let frame = support::perception_frame_for_profile_at_tick(
                    i as u64 + 1,
                    tick.raw(),
                    SensorProfile::PrivilegedAffordanceV1,
                    i % 2 == 0,
                    2,
                );
                let (frame, recall) = support::try_empty_recall(&frame).unwrap();
                let upload = backend.prepare_memory_context_upload(*handle, &frame, &recall).unwrap();
                let physiology = support::test_physiology(i as u64 + 1, phenotype).unwrap();
                uploads.push(support::bind_chemistry_receptor_effects(upload, phenotype, &physiology, tick).unwrap());
                frames.push(frame);
            }
            let inputs = handles
                .iter()
                .zip(&frames)
                .zip(&uploads)
                .map(|((h, f), u)| GpuClosedLoopMemoryTickInput::try_new(*h, f, u).unwrap())
                .collect();
            let batch = GpuClosedLoopMemoryBatchInput::try_new(inputs).unwrap();
            let sampling = (0..50)
                .map(|i| GpuTrainingSamplingConfig {
                    seed: 19,
                    counter: round as u32 * 50 + i,
                    temperature: 1.0,
                    demonstrator: None,
                })
                .collect::<Vec<_>>();
            let completed_before = backend.completed_dispatch_count();
            assert_eq!(completed_before, round);
            let outcomes = backend.tick_memory_batch_training(&batch, &sampling).unwrap();
            let (after, after_activity) = capture_boundary(&mut backend, &handles, tick);
            let completed_after = backend.completed_dispatch_count();
            assert_eq!(completed_after, completed_before + 1);
            assert_eq!(outcomes.len(), 50);
            for (i, ((pre, post), outcome)) in before.iter().zip(&after).zip(&outcomes).enumerate() {
                let old_activity = &before_activity[i];
                let activity = &after_activity[i];
                let behavior = outcome.training_rollout.as_ref().unwrap();
                let pending = outcome.pending_eligibility.identity();
                let diagnostic = format!(
                "round={round} organism={} tick={} logical={}->{} receipt={} cursor={}->{} completed={completed_before}->{completed_after}",
                i + 1, tick.raw(), pre.logical_dispatch_generation,
                post.logical_dispatch_generation, behavior.dispatch_generation,
                old_activity.next_sequence_cursor, activity.next_sequence_cursor,
            );
                eprintln!("{diagnostic}");
                assert_eq!(pre.handle, handles[i], "{diagnostic}");
                assert_eq!(post.handle, handles[i], "{diagnostic}");
                assert_eq!(pre.tick, tick.raw(), "{diagnostic}");
                assert_eq!(post.tick, tick.raw(), "{diagnostic}");
                assert_eq!(pre.logical_dispatch_generation, 1, "{diagnostic}");
                // Every newly admitted resident has the next nonzero dispatch
                // label already. Its first commit retains that label; subsequent
                // commits advance it. Cursors and receipts prove actual work.
                assert_eq!(post.logical_dispatch_generation, round + 1, "{diagnostic}");
                if round == 0 {
                    assert_eq!(post.logical_dispatch_generation, pre.logical_dispatch_generation, "{diagnostic}");
                } else {
                    assert_eq!(post.logical_dispatch_generation, pre.logical_dispatch_generation + 1, "{diagnostic}");
                }
                assert_eq!(old_activity.next_sequence_cursor, round + 1, "{diagnostic}");
                assert_eq!(activity.next_sequence_cursor, round + 2, "{diagnostic}");
                assert_eq!(pre.active_weight_generation, post.active_weight_generation, "{diagnostic}");
                assert_eq!(pre.active_weight_bank, post.active_weight_bank, "{diagnostic}");
                assert_eq!(outcome.handle, handles[i], "{diagnostic}");
                assert_eq!(outcome.dispatch_generation, post.logical_dispatch_generation, "{diagnostic}");
                assert_eq!(outcome.frame_digest, frames[i].frame_digest(), "{diagnostic}");
                assert_eq!(outcome.active_activation_side, post.active_activation_side, "{diagnostic}");
                assert_eq!(behavior.organism_id, i as u64 + 1, "{diagnostic}");
                assert_eq!(behavior.tick, tick.raw(), "{diagnostic}");
                assert_eq!(behavior.dispatch_generation, outcome.dispatch_generation, "{diagnostic}");
                assert_eq!(behavior.frame_digest, outcome.frame_digest, "{diagnostic}");
                assert_eq!(behavior.active_weight_generation, post.active_weight_generation, "{diagnostic}");
                assert_eq!(behavior.sampling, sampling[i], "{diagnostic}");
                assert!(behavior.on_policy_log_probability().unwrap().is_finite(), "{diagnostic}");
                assert_eq!(pending.handle_generation(), handles[i].generation(), "{diagnostic}");
                assert_eq!(pending.phenotype_hash(), handles[i].phenotype_hash(), "{diagnostic}");
                assert_eq!(pending.dispatch_generation(), outcome.dispatch_generation, "{diagnostic}");
                assert_eq!(pending.originating_tick(), tick, "{diagnostic}");
                assert_eq!(pending.frame_digest(), outcome.frame_digest, "{diagnostic}");
                assert_eq!(pending.active_activation_side(), post.active_activation_side, "{diagnostic}");
                assert_eq!(
                    backend.pending_eligibility(handles[i]).unwrap(),
                    Some(outcome.pending_eligibility),
                    "{diagnostic}"
                );
                assert_eq!(activity.pressure, Some(outcome.pressure), "{diagnostic}");
                assert_eq!(activity.throttle.as_ref(), Some(&outcome.throttle), "{diagnostic}");
                assert_eq!(activity.work.as_ref(), Some(&outcome.work), "{diagnostic}");
                for (owner, slot, generation, receipt_tick, dispatch, digest, cursor) in [
                    (
                        outcome.pressure.organism_id_raw,
                        outcome.pressure.handle_slot,
                        outcome.pressure.handle_generation,
                        outcome.pressure.tick,
                        outcome.pressure.dispatch_generation,
                        outcome.pressure.frame_digest,
                        outcome.pressure.sequence_cursor,
                    ),
                    (
                        outcome.throttle.organism_id_raw,
                        outcome.throttle.handle_slot,
                        outcome.throttle.handle_generation,
                        outcome.throttle.tick,
                        outcome.throttle.dispatch_generation,
                        outcome.throttle.frame_digest,
                        outcome.throttle.sequence_cursor,
                    ),
                    (
                        outcome.work.organism_id_raw,
                        outcome.work.handle_slot,
                        outcome.work.handle_generation,
                        outcome.work.tick,
                        outcome.work.dispatch_generation,
                        outcome.work.frame_digest,
                        outcome.work.sequence_cursor,
                    ),
                ] {
                    assert_eq!(owner, i as u64 + 1, "{diagnostic}");
                    assert_eq!(slot, handles[i].slot(), "{diagnostic}");
                    assert_eq!(generation, handles[i].generation(), "{diagnostic}");
                    assert_eq!(receipt_tick, tick.raw(), "{diagnostic}");
                    assert_eq!(dispatch, post.logical_dispatch_generation, "{diagnostic}");
                    assert_eq!(digest, outcome.frame_digest.0, "{diagnostic}");
                    assert_eq!(cursor, old_activity.next_sequence_cursor, "{diagnostic}");
                }
                backend.discard_pending_eligibility(handles[i], pending).unwrap();
                assert!(backend.pending_eligibility(handles[i]).unwrap().is_none(), "{diagnostic}");
                assert_eq!(backend.snapshot_activity_state(handles[i]).unwrap(), *activity, "{diagnostic}");
                assert_eq!(backend.completed_dispatch_count(), completed_after, "{diagnostic}");
            }
            // Verify scalar generation neutrality with one batch readback, rather
            // than mapping fifty private buffers again just for their host labels.
            let requests = handles.iter().map(|h| (*h, tick)).collect::<Vec<_>>();
            let discarded = backend.capture_training_states(&requests).unwrap();
            for (post, discarded) in after.iter().zip(&discarded) {
                assert_eq!(post.handle, discarded.handle);
                assert_eq!(
                    post.logical_dispatch_generation,
                    discarded.logical_dispatch_generation,
                    "round={round} organism={:?} discard changed logical label {}->{}",
                    post.handle.organism_id(),
                    post.logical_dispatch_generation,
                    discarded.logical_dispatch_generation
                );
            }
            assert!(before.iter().zip(&after).any(|(a, b)| a.mutable_words != b.mutable_words));
        }
        assert_eq!(backend.training_capture_metrics().batch_captures, 6);
        assert_eq!(backend.training_capture_metrics().captured_rows, 300);
    }
}

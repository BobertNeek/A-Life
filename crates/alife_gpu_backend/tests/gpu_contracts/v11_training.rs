mod v11 {
    use crate::{discard_tick, poll_capture_ready, support};
    use alife_core::sleep::SleepReplayEvidence;
    use alife_core::{
        BrainCapacityClass, CandidateActionFamily, CoactivationEvidence, CompiledSynapseKind, DendriticBranch,
        DendriticBranchSet, DendriticInputRef, OrganismId, SensorProfile, StructuralPlasticityConfig,
        StructuralPlasticityState,
    };
    use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile, GpuV11MutableStateProbe};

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
        let (_, tick) = support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &frame).unwrap();
        discard_tick(&mut backend, &tick);
        let after = backend.checkpoint_live_topology(handle).unwrap();
        assert_ne!(after.v11_checkpoint.vnext_kv_scratchpad, seeded.vnext_kv_scratchpad);
        assert_eq!(backend.checkpoint_v11(handle).unwrap(), after.v11_checkpoint);
        assert!(after.v11_checkpoint.vnext_kv_scratchpad.iter().any(|&v| v != 0.));
        let time = alife_core::Tick::new(78);
        #[cfg(feature = "training-rollout")]
        {
            assert_eq!(backend.capture_training_state(handle, time).unwrap().v11, after.v11_checkpoint);
            assert_eq!(backend.capture_training_states(&[(handle, time)]).unwrap()[0].v11, after.v11_checkpoint);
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
        let capture = poll_capture_ready(&mut backend, &mut pending);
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
            .find(|f| f.family() == CandidateActionFamily::Inspect)
            .expect("controlled phenotype has an Inspect decoder family");
        let structural_target = phenotype.synapses()[inspect_family.decoder_synapse_start() as usize].source();
        let recurrent_count =
            phenotype.synapses().iter().filter(|s| s.kind() == CompiledSynapseKind::Recurrent).count() as u32;
        let inspect_decoder_local = inspect_family
            .decoder_synapse_start()
            .checked_sub(recurrent_count)
            .expect("Inspect family is in the decoder span");
        let structural_route = phenotype
            .projections()
            .iter()
            .map(|p| p.route_index())
            .find(|&r| r > 0 && r < 16)
            .expect("controlled phenotype has a nonzero bounded route");
        let source = motor_start + 1;
        assert!(source < phenotype.neuron_count());
        let branches = DendriticBranchSet::new(
            (0..usize::from(phenotype.candidate_decoder().motor_width()))
                .map(|i| {
                    let target = motor_start + i as u32;
                    let second = if target + 1 < phenotype.neuron_count() { target + 1 } else { target };
                    DendriticBranch::new(
                        target,
                        -1.0,
                        6.0,
                        vec![
                            DendriticInputRef::new(target, 1.0).unwrap(),
                            DendriticInputRef::new(second, 1.0).unwrap(),
                        ],
                    )
                    .unwrap()
                })
                .collect(),
        )
        .unwrap();

        let mut backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
        let physiology = support::test_physiology(1, &phenotype).unwrap();
        let handles = std::array::from_fn::<_, 4, _>(|i| {
            backend.insert_brain(OrganismId(i as u64 + 1), phenotype.clone()).unwrap()
        });
        let [control, _branch_subject, growth_subject, prune_subject] = handles;
        assert!(!backend.checkpoint_v11(control).unwrap().dendritic_branches.is_empty());
        backend.set_v11_dendritic_branches(control, DendriticBranchSet::default()).unwrap();

        let tick_batch = |backend: &mut GpuClosedLoopBackend, tick| {
            let frames = handles.map(|h| {
                support::perception_frame_for_profile_at_tick(
                    h.organism_id().raw(),
                    tick,
                    SensorProfile::PrivilegedAffordanceV1,
                    true,
                    2,
                )
            });
            let rows = std::array::from_fn::<_, 4, _>(|i| (handles[i], &phenotype, &physiology, &frames[i]));
            support::tick_chemistry_batch(backend, &rows).unwrap().into_iter().unzip::<_, _, Vec<_>, Vec<_>>()
        };

        for tick in &tick_batch(&mut backend, 77).1 {
            discard_tick(&mut backend, tick);
        }
        backend.set_v11_dendritic_branches(growth_subject, branches.clone()).unwrap();
        backend.set_v11_dendritic_branches(prune_subject, branches).unwrap();
        let (branch_frames, branch_ticks) = tick_batch(&mut backend, 78);
        assert_ne!(branch_ticks[0].selection.logit.to_bits(), branch_ticks[1].selection.logit.to_bits());
        assert!(
            branch_ticks[1].v11_work.dendritic.branches_evaluated > 0
                && branch_ticks[1].v11_work.dendritic.inputs_evaluated >= 2
                && branch_ticks[1].v11_work.dendritic.gated_branches > 0
        );
        assert_eq!(
            branch_frames[1].candidates()[branch_ticks[1].selection.candidate_index as usize].family,
            CandidateActionFamily::Inspect
        );
        for tick in &branch_ticks {
            discard_tick(&mut backend, tick);
        }

        for handle in [growth_subject, prune_subject] {
            let mut cp = backend.checkpoint_v11(handle).unwrap();
            cp.structural =
                StructuralPlasticityState::new(phenotype.neuron_count(), prune_config(structural_route + 1)).unwrap();
            backend.restore_v11(handle, cp).unwrap();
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
        let subjects = [growth_subject, prune_subject].map(|h| {
            let orig = backend.read_v11_mutable_state_for_test(h, inspect_decoder_local, structural_target).unwrap();
            backend
                .seed_v11_mutable_state_for_test(h, inspect_decoder_local, structural_target, learned_state)
                .unwrap();
            (h, orig.decoder_eligibility_banks)
        });
        let rollback_cp = backend.checkpoint_v11(growth_subject).unwrap();
        let invalid = CoactivationEvidence { target: phenotype.neuron_count(), ..evidence };
        assert!(backend.apply_v11_structural_phase(growth_subject, &[invalid]).is_err());
        assert_eq!(backend.checkpoint_v11(growth_subject).unwrap(), rollback_cp);
        assert_eq!(
            backend.read_v11_mutable_state_for_test(growth_subject, inspect_decoder_local, structural_target).unwrap(),
            learned_state
        );
        let growth_work = backend.apply_v11_structural_phase(growth_subject, &[evidence]).unwrap();
        assert!(
            growth_work.structural.accepted_edges == 1
                && growth_work.structural.candidate_comparisons <= 8
                && growth_work.structural.active_edges > 0
        );
        assert_eq!(
            backend.checkpoint_v11(growth_subject).unwrap().sparse_spans[0].edges[0].route,
            u32::from(structural_route)
        );
        let readback_before = backend.mutable_slot_readback_metrics();
        let growth_live = backend.checkpoint_live_topology(growth_subject).unwrap();
        let readback_after = backend.mutable_slot_readback_metrics();
        assert_eq!(
            readback_after.calls - readback_before.calls,
            1,
            "live topology capture must batch immutable plan and weight ranges into one readback"
        );
        assert!(readback_after.bytes > readback_before.bytes);
        let mut tampered = growth_live.clone();
        tampered.canonical_digest[0] ^= 1;
        assert!(tampered.validate_for_capacity(&BrainCapacityClass::n512()).is_err());
        assert_eq!(
            (growth_live.total_synapse_count, growth_live.recurrent_synapse_count),
            (phenotype.budgets().global.total_synapses + 1, phenotype.budgets().global.recurrent_synapses + 1)
        );
        assert_eq!(
            backend.read_v11_mutable_state_for_test(growth_subject, inspect_decoder_local, structural_target).unwrap(),
            learned_state
        );

        let _ = backend.apply_v11_structural_phase(prune_subject, &[evidence]).unwrap();
        let mut prune_cp = backend.checkpoint_v11(prune_subject).unwrap();
        prune_cp.structural.record_edge_support(source, structural_target, 0).unwrap();
        backend.restore_v11(prune_subject, prune_cp).unwrap();
        let prune_work = backend.apply_v11_structural_phase(prune_subject, &[]).unwrap();
        assert_eq!((prune_work.structural.pruned_edges, prune_work.structural.active_edges), (1, 0));
        let pruned_live = backend.checkpoint_live_topology(prune_subject).unwrap();
        assert_eq!(
            (pruned_live.total_synapse_count, pruned_live.recurrent_synapse_count),
            (phenotype.budgets().global.total_synapses, phenotype.budgets().global.recurrent_synapses)
        );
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
        backend
            .apply_v11_sleep_structural_phase(prune_subject, &SleepReplayEvidence::new(replay, Vec::new()).unwrap())
            .unwrap();

        let (structural_frames, structural_ticks) = tick_batch(&mut backend, 79);
        assert_ne!(structural_ticks[2].selection.logit.to_bits(), structural_ticks[3].selection.logit.to_bits());
        assert!(
            structural_ticks[2].v11_work.dendritic.work_units > 0
                && structural_ticks[2].v11_work.dendritic.gated_branches > 0
                && structural_ticks[2].v11_work.cognitive.structural_ops > 0
                && structural_ticks[2].v11_work.structural.active_edges > 0
                && structural_ticks[3].v11_work.structural.active_edges == 0
        );
        assert_eq!(
            structural_frames[2].candidates()[structural_ticks[2].selection.candidate_index as usize].family,
            CandidateActionFamily::Inspect
        );
        for tick in &structural_ticks {
            discard_tick(&mut backend, tick);
        }
    }
}

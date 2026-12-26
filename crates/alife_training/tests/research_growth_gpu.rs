//! Headless hardware parity on two detached research slots. Reuse the
//! backend's perception, chemistry and empty-recall fixtures, with no world.
#[path = "../../alife_gpu_backend/tests/support/mod.rs"]
mod support;

use alife_core::{BrainCapacityClass, BrainPhenotype, OrganismId, PhenotypeCompiler, Tick};
use alife_gpu_backend::{
    GpuBrainCheckpointParts, GpuBrainCheckpointSnapshot, GpuBrainRestoreRequest, GpuClosedLoopBackend,
    GpuClosedLoopTick, GpuLiveTopologyCheckpointV1, GpuRuntimeProfile, GpuV11Checkpoint,
};
use alife_training::research_growth::{r86_source, rich_fixture, ResearchSource, SealedBrain};

fn run(
    p: &BrainPhenotype,
    checkpoint: GpuV11Checkpoint,
    sealed: Option<&SealedBrain>,
    chemistry: &alife_core::CreaturePhenotype,
) -> Vec<(GpuClosedLoopTick, GpuBrainCheckpointParts, GpuV11Checkpoint)> {
    let id = sealed.map_or(OrganismId(57), |s| s.parts.organism_id);
    let mut backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
    let hardware = backend.hardware_receipt();
    eprintln!("{} / {} / {} neurons", hardware.adapter_name, hardware.backend_api, p.neuron_count());
    let research = p.brain_class_id() == BrainCapacityClass::N4096_RESEARCH_ID;
    if research {
        assert!(backend.insert_brain(id, p.clone()).is_err());
    }
    let handle = if let Some(s) = sealed {
        let snapshot = GpuBrainCheckpointSnapshot::try_from_parts(s.parts.clone()).unwrap();
        let request = GpuBrainRestoreRequest::try_new(snapshot).unwrap();
        let receipt = if research {
            backend.restore_research_brain_with_topology(id, p.clone(), Some(checkpoint.clone()), request)
        } else {
            let plan = GpuLiveTopologyCheckpointV1::recompile_for_phenotype(p, checkpoint.clone()).unwrap();
            backend.restore_brain_with_live_topology(id, p.clone(), plan, request)
        }
        .unwrap();
        assert_eq!(receipt.checkpoint_digest, s.canonical_digest);
        let loaded = backend.snapshot_brain(receipt.handle, s.parts.checkpoint_tick).unwrap();
        assert_eq!(loaded.canonical_digest(), s.canonical_digest);
        let plan = backend.checkpoint_live_topology(receipt.handle).unwrap();
        assert_eq!(plan.canonical_digest, s.topology_digest);
        if !research {
            let rebound = SealedBrain::from_snapshot(loaded, p, &plan).unwrap();
            assert!(rebound == *s);
        }
        receipt.handle
    } else {
        let h =
            if research { backend.insert_research_brain(id, p.clone()) } else { backend.insert_brain(id, p.clone()) }
                .unwrap();
        backend.restore_v11(h, checkpoint.clone()).unwrap();
        h
    };
    assert!(backend.checkpoint_v11(handle).unwrap() == checkpoint);
    let mut traces = Vec::new();
    for (i, nonzero) in [true, false, true].into_iter().enumerate() {
        let tick = 1001 + i as u64;
        let frame = support::perception_frame_for_profile_at_tick(id.raw(), tick, p.sensor_profile(), nonzero, 2);
        let (_, step) =
            support::tick_chemistry_batch(&mut backend, &[(handle, p, chemistry, &frame)]).unwrap().pop().unwrap();
        // The lab has no action/outcome to credit. Close each synthetic
        // transaction explicitly before reading the two physical sides.
        backend.discard_pending_eligibility(handle, step.pending_eligibility.identity()).unwrap();
        let state = backend.snapshot_brain(handle, Tick::new(tick)).unwrap().into_parts();
        traces.push((step, state, backend.checkpoint_v11(handle).unwrap()));
    }
    backend.remove_brain(handle).unwrap();
    traces
}

#[test]
fn research_growth_r86_anchored_state_and_reserve_on_hardware() {
    compare_hardware(r86_source().unwrap());
}

#[test]
fn research_growth_v5_restores_sealed_banks_and_runs_on_hardware() {
    compare_hardware(rich_fixture().unwrap());
}

fn compare_hardware(source: ResearchSource) {
    let p = PhenotypeCompiler::compile_validated(&source.compiler_inputs, &BrainCapacityClass::n2048()).unwrap();
    let bundle = source.migrate().unwrap();
    let g = bundle.growth;
    let chemistry = support::test_physiology(57, &p).unwrap();
    let old = run(&p, source.v11_checkpoint, source.sealed_brain.as_ref(), &chemistry);
    let new = run(&g.migration.phenotype, g.v11_checkpoint, g.sealed_brain.as_ref(), &chemistry);
    let map = &g.migration.receipt.source_to_target_neurons;
    let mut anchored = vec![false; 4096];
    for &id in map {
        anchored[id as usize] = true;
    }
    let mut nonzero = 0;
    for ((a, x, va), (b, y, vb)) in old.iter().zip(&new) {
        assert_eq!(a.throttle.microsteps, b.throttle.microsteps);
        assert_eq!(a.throttle.enabled_route_ids, b.throttle.enabled_route_ids);
        assert_eq!(a.selection.candidate_index, b.selection.candidate_index);
        assert_eq!(a.selection.logit, b.selection.logit);
        assert_eq!(a.selection.confidence, b.selection.confidence);
        assert_eq!(a.factorized_motor_candidates, b.factorized_motor_candidates);
        assert_eq!(a.speech_payload, b.speech_payload);
        assert_eq!(a.v11_work.dendritic, b.v11_work.dendritic);
        assert_eq!(va.vnext_kv_scratchpad, vb.vnext_kv_scratchpad);
        assert_eq!(x.active_activation_side, y.active_activation_side);
        for (before, after, stride) in [
            (&x.activation_a_bits, &y.activation_a_bits, 1),
            (&x.activation_b_bits, &y.activation_b_bits, 1),
            (&x.neuron_homeostasis_bits, &y.neuron_homeostasis_bits, 2),
        ] {
            for (i, &j) in map.iter().enumerate() {
                for lane in 0..stride {
                    let v = before[i * stride + lane];
                    assert_eq!(v, after[j as usize * stride + lane], "neuron {i} mapped to {j}, lane {lane}");
                    nonzero += usize::from(f32::from_bits(v) != 0.);
                }
            }
            for (i, &active) in anchored.iter().enumerate() {
                if !active {
                    assert!(
                        after[i * stride..(i + 1) * stride].iter().all(|&bits| f32::from_bits(bits) == 0.),
                        "nonzero reserve at {i}"
                    );
                }
            }
        }
    }
    assert!(nonzero > 0);
    eprintln!("{} hardware ticks, {nonzero} nonzero inherited state words, all reserve lanes silent", old.len());
}

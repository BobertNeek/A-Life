use super::*;
use alife_core::{
    BrainGenome, DevelopmentState, NormalizedScalar, PhenotypeCompiler, SensorProfile,
};

fn rewind_round_trip(selected: PreselectedGpuAdapter) {
    let profile = GpuRuntimeProfile::production_v1();
    let selector = selected.selector();
    let mut foreign = selector.clone();
    foreign.device_id ^= 1;
    assert!(GpuClosedLoopBackend::preselect_matching_adapter(profile, &foreign).is_err());
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(741, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    let phenotype = PhenotypeCompiler::compile_testing_procedural_baseline(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    let mut source =
        GpuClosedLoopBackend::new_production_from_preselected_adapter(selected, profile).unwrap();
    let source_handle = source
        .insert_brain(OrganismId(741), phenotype.clone())
        .unwrap();
    let cut = source
        .capture_portable_typed_cut_from_production(source_handle, Tick::ZERO)
        .unwrap();
    drop(source);
    let selected = GpuClosedLoopBackend::preselect_matching_adapter(profile, &selector).unwrap();
    let mut gpu =
        GpuClosedLoopBackend::new_workbench_from_preselected_adapter(selected, profile).unwrap();
    gpu.set_workbench_admitted_wave_slots(2).unwrap();
    assert!(matches!(
        gpu.insert_brain(OrganismId(741), phenotype),
        Err(ScaffoldContractError::BrainOwnershipMismatch)
    ));
    let a = gpu.restore_workbench_clone_from_typed_cut(&cut).unwrap();
    let b = gpu.restore_workbench_clone_from_typed_cut(&cut).unwrap();
    assert_eq!(a.organism_id(), b.organism_id());
    assert_ne!(a.generation(), b.generation());
    assert!(matches!(
        gpu.snapshot_brain(a, Tick::ZERO),
        Err(ScaffoldContractError::BrainOwnershipMismatch)
    ));
    assert!(matches!(
        gpu.checkpoint_live_topology(a),
        Err(ScaffoldContractError::BrainOwnershipMismatch)
    ));
    assert!(matches!(
        gpu.capture_same_slot_hot_snapshots_batch(&[a], SnapshotCacheBacking::Vram, 0),
        Err(WorkbenchGpuError::CapacityExceeded(_))
    ));
    let host = gpu
        .capture_same_slot_hot_snapshots_batch(&[a, b], SnapshotCacheBacking::Host, 0)
        .unwrap();
    let vram = gpu
        .capture_same_slot_hot_snapshots_batch(&[a, b], SnapshotCacheBacking::Vram, u64::MAX)
        .unwrap();
    assert!(gpu.workbench_vram_cache_bytes() > 0);
    assert!(matches!(
        gpu.restore_same_slot_hot_snapshots_batch(&[a], &[&host[1]]),
        Err(WorkbenchGpuError::Recoverable(_))
    ));
    for snapshots in [&host, &vram] {
        for handle in [a, b] {
            let resident = gpu.clone_resident(handle).unwrap();
            let slot = resident.ranges.layout.activation_a_words.start;
            let bucket = gpu.class_buckets[&handle.class_id.raw()]
                .bucket_for_handle(handle)
                .unwrap();
            gpu.queue.write_buffer(
                bucket.buffers.neural_buffers()[6],
                u64::from(slot) * 4,
                bytemuck::bytes_of(&0.125_f32),
            );
        }
        gpu.restore_same_slot_hot_snapshots_batch(&[a, b], &[&snapshots[0], &snapshots[1]])
            .unwrap();
        let rewound = gpu.capture_workbench_typed_cut(a, Tick::ZERO).unwrap();
        assert_eq!(rewound.checkpoint, cut.checkpoint);
    }
    drop(vram);
    assert_eq!(gpu.workbench_vram_cache_bytes(), 0);
    gpu.remove_workbench_clones_batch(&[a, b]).unwrap();
    assert!(gpu
        .restore_same_slot_hot_snapshots_batch(&[a], &[&host[0]])
        .is_err());
}

#[test]
fn hot_weight_workbench_software_vulkan_residency_and_rewind() {
    let profile = GpuRuntimeProfile::production_v1();
    match GpuClosedLoopBackend::preselect_software_vulkan_runtime_test_adapter(profile) {
        Ok(adapter) => rewind_round_trip(adapter),
        Err(error) => eprintln!("software Vulkan fixture unavailable: {error}"),
    }
}

#[test]
#[ignore = "physical GPU qualification"]
fn hot_weight_workbench_physical_residency_and_rewind() {
    rewind_round_trip(
        GpuClosedLoopBackend::preselect_required_adapter(GpuRuntimeProfile::production_v1())
            .unwrap(),
    );
}

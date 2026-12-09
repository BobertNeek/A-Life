//! Shared-backend admission and VRAM accounting tests.

mod support;

#[cfg(feature = "gpu-tests")]
use alife_core::OrganismId;
use alife_core::{BrainCapacityClass, SensorProfile};
use alife_gpu_backend::GpuClassBucketPlan;
#[cfg(feature = "gpu-tests")]
use alife_gpu_backend::GpuRuntimeBudget;

use support::scaling::populated;
#[cfg(feature = "gpu-tests")]
use support::scaling::{bounded_profile, finalized_memory_frame};

#[test]
fn slot_receipt_accounts_for_every_gpu_buffer_category() {
    for capacity in BrainCapacityClass::production_classes() {
        let phenotype = populated(capacity, 4_411, SensorProfile::GroundedObjectSlotsV1);
        let plan = GpuClassBucketPlan::for_phenotype(&phenotype).unwrap();
        let receipt = plan.slot_allocation_receipt().unwrap();
        assert_eq!(
            receipt.logical_slot_commit_bytes,
            receipt.per_slot_component_bytes().checked_sum().unwrap()
        );
        assert!(receipt.shared_class_bytes > 0);
        assert!(receipt.immutable_topology_bytes > 0);
        assert!(receipt.activation_bytes > 0);
        assert!(receipt.learning_bytes > 0);
        assert!(receipt.candidate_and_memory_bytes > 0);
        assert!(receipt.diagnostic_and_readback_bytes > 0);
        assert!(receipt.staging_bytes > 0);
        receipt.validate_contract().unwrap();
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
fn admission_is_runtime_budgeted_and_release_reclaims_exact_bytes() {
    use alife_gpu_backend::{
        GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput,
    };

    let phenotype = populated(
        BrainCapacityClass::n512(),
        4_412,
        SensorProfile::GroundedObjectSlotsV1,
    );
    let slot_bytes = GpuClassBucketPlan::for_phenotype(&phenotype)
        .unwrap()
        .slot_allocation_receipt()
        .unwrap()
        .logical_slot_commit_bytes;
    let profile = bounded_profile(slot_bytes * 2, 512 * 1024 * 1024, 2, 2);
    let mut backend = GpuClosedLoopBackend::new_required(profile).unwrap();
    let physiology = support::test_physiology(4_412, &phenotype).unwrap();
    let a = backend
        .insert_brain(OrganismId(1), phenotype.clone())
        .unwrap();
    let b = backend
        .insert_brain(OrganismId(2), phenotype.clone())
        .unwrap();
    assert_eq!(
        backend
            .admission_receipt()
            .last_event
            .expect("retained-slot admission event")
            .event_kind_raw,
        2
    );
    assert!(backend
        .insert_brain(OrganismId(3), phenotype.clone())
        .is_err());

    let (stale_frame, stale_recall) = finalized_memory_frame(1, 101);
    let stale_upload = backend
        .prepare_memory_context_upload(a, &stale_frame, &stale_recall)
        .unwrap();
    let stale_upload = support::bind_chemistry_receptor_effects(
        stale_upload,
        &phenotype,
        &physiology,
        stale_frame.tick(),
    )
    .unwrap();
    let (live_frame, live_recall) = finalized_memory_frame(2, 101);
    let live_upload = backend
        .prepare_memory_context_upload(b, &live_frame, &live_recall)
        .unwrap();
    let live_upload = support::bind_chemistry_receptor_effects(
        live_upload,
        &phenotype,
        &physiology,
        live_frame.tick(),
    )
    .unwrap();

    let before_release = backend.admission_receipt().clone();
    backend.remove_brain(a).unwrap();
    let after_release = backend.admission_receipt().clone();
    assert_eq!(
        before_release.logical_committed_bytes - after_release.logical_committed_bytes,
        slot_bytes
    );
    assert_eq!(
        before_release.physical_allocated_bytes,
        after_release.physical_allocated_bytes
    );
    assert_eq!(
        after_release.physical_unused_retained_bytes,
        before_release.physical_unused_retained_bytes + slot_bytes
    );
    let release = after_release.last_event.unwrap();
    assert_eq!(release.event_kind_raw, 3);
    assert_eq!(
        release.logical_committed_before_bytes,
        before_release.logical_committed_bytes
    );
    assert_eq!(
        release.logical_committed_after_bytes,
        after_release.logical_committed_bytes
    );
    assert_eq!(
        release.physical_allocated_before_bytes,
        release.physical_allocated_after_bytes
    );
    assert_eq!(after_release.live_brains, 1);

    let stale =
        GpuClosedLoopMemoryBatchInput::try_new(vec![GpuClosedLoopMemoryTickInput::try_new(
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
    backend
        .discard_pending_eligibility(b, tick.pending_eligibility.identity())
        .unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn mixed_class_memory_batch_preserves_input_identity_on_one_backend() {
    use alife_gpu_backend::{
        GpuClosedLoopBackend, GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput,
    };

    let capacities = [
        BrainCapacityClass::n512(),
        BrainCapacityClass::n1024(),
        BrainCapacityClass::n2048(),
    ];
    let profile = bounded_profile(512 * 1024 * 1024, 768 * 1024 * 1024, 3, 1);
    let mut backend = GpuClosedLoopBackend::new_required(profile).unwrap();
    let phenotypes = capacities.map(|capacity| {
        populated(
            capacity,
            4_500 + u64::from(capacity.id().raw()),
            SensorProfile::GroundedObjectSlotsV1,
        )
    });
    let physiologies = std::array::from_fn::<_, 3, _>(|index| {
        support::test_physiology(
            4_500 + u64::from(capacities[index].id().raw()),
            &phenotypes[index],
        )
        .unwrap()
    });
    let handles = std::array::from_fn::<_, 3, _>(|index| {
        let capacity = capacities[index];
        let organism = OrganismId(20 + u64::from(capacity.id().raw()));
        backend
            .insert_brain(organism, phenotypes[index].clone())
            .unwrap()
    });
    assert_eq!(backend.allocated_class_arena_count_for_test(), 3);
    assert_eq!(backend.admission_receipt().live_brains, 3);

    let (frame_512, recall_512) = finalized_memory_frame(handles[0].organism_id().raw(), 501);
    let (frame_1024, recall_1024) = finalized_memory_frame(handles[1].organism_id().raw(), 501);
    let (frame_2048, recall_2048) = finalized_memory_frame(handles[2].organism_id().raw(), 501);
    let upload_512 = backend
        .prepare_memory_context_upload(handles[0], &frame_512, &recall_512)
        .unwrap();
    let upload_512 = support::bind_chemistry_receptor_effects(
        upload_512,
        &phenotypes[0],
        &physiologies[0],
        frame_512.tick(),
    )
    .unwrap();
    let upload_1024 = backend
        .prepare_memory_context_upload(handles[1], &frame_1024, &recall_1024)
        .unwrap();
    let upload_1024 = support::bind_chemistry_receptor_effects(
        upload_1024,
        &phenotypes[1],
        &physiologies[1],
        frame_1024.tick(),
    )
    .unwrap();
    let upload_2048 = backend
        .prepare_memory_context_upload(handles[2], &frame_2048, &recall_2048)
        .unwrap();
    let upload_2048 = support::bind_chemistry_receptor_effects(
        upload_2048,
        &phenotypes[2],
        &physiologies[2],
        frame_2048.tick(),
    )
    .unwrap();
    let expected_order = [handles[2], handles[0], handles[1]];
    let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![
        GpuClosedLoopMemoryTickInput::try_new(handles[2], &frame_2048, &upload_2048).unwrap(),
        GpuClosedLoopMemoryTickInput::try_new(handles[0], &frame_512, &upload_512).unwrap(),
        GpuClosedLoopMemoryTickInput::try_new(handles[1], &frame_1024, &upload_1024).unwrap(),
    ])
    .unwrap();
    let ticks = backend.tick_memory_batch(&batch).unwrap();
    assert_eq!(
        ticks.iter().map(|tick| tick.handle).collect::<Vec<_>>(),
        expected_order
    );
    assert!(ticks
        .iter()
        .all(|tick| tick.dispatch_generation == ticks[0].dispatch_generation));
    for tick in ticks {
        let binding = tick
            .memory_context_binding
            .expect("finalized memory binding");
        assert_eq!(binding.slot, tick.handle.slot());
        assert_eq!(binding.slot_generation, tick.handle.generation());
        backend
            .discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity())
            .unwrap();
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
fn adapter_validation_rejects_each_missing_feature_limit_and_alignment() {
    let capacity = BrainCapacityClass::n512();
    let phenotype = populated(capacity, 4_430, SensorProfile::GroundedObjectSlotsV1);
    let profile = bounded_profile(128 * 1024 * 1024, 256 * 1024 * 1024, 4, 2);
    let sufficient = GpuRuntimeBudget::minimum_for_testing(profile, capacity.execution()).unwrap();
    GpuClassBucketPlan::validate_adapter(&phenotype, &sufficient).unwrap();

    let mut cases: Vec<(&str, GpuRuntimeBudget)> = Vec::new();
    macro_rules! below {
        ($name:literal, $field:ident) => {{
            let mut value = sufficient;
            value.$field = value.$field.saturating_sub(1);
            cases.push(($name, value));
        }};
    }
    below!("max buffer size", max_buffer_size);
    below!("storage binding size", max_storage_buffer_binding_size);
    below!("bind groups", max_bind_groups);
    below!("bindings per group", max_bindings_per_bind_group);
    below!("storage buffers", max_storage_buffers_per_shader_stage);
    below!("uniform buffers", max_uniform_buffers_per_shader_stage);
    below!(
        "dynamic storage buffers",
        max_dynamic_storage_buffers_per_pipeline_layout
    );
    below!(
        "dynamic uniform buffers",
        max_dynamic_uniform_buffers_per_pipeline_layout
    );
    below!("workgroup storage", max_compute_workgroup_storage_size);
    below!("workgroup x", max_compute_workgroup_size_x);
    below!("workgroup y", max_compute_workgroup_size_y);
    below!("workgroup z", max_compute_workgroup_size_z);
    below!(
        "workgroup invocations",
        max_compute_invocations_per_workgroup
    );
    below!(
        "workgroups per dimension",
        max_compute_workgroups_per_dimension
    );
    let mut missing_feature = sufficient;
    missing_feature.available_feature_mask &= !missing_feature.required_feature_mask;
    missing_feature.required_feature_mask = 1;
    cases.push(("required feature", missing_feature));
    let mut storage_alignment = sufficient;
    storage_alignment.storage_alignment_bytes =
        storage_alignment.storage_alignment_bytes.saturating_mul(2);
    cases.push(("storage alignment", storage_alignment));
    let mut uniform_alignment = sufficient;
    uniform_alignment.uniform_alignment_bytes =
        uniform_alignment.uniform_alignment_bytes.saturating_mul(2);
    cases.push(("uniform alignment", uniform_alignment));
    let mut copy_alignment = sufficient;
    copy_alignment.copy_buffer_alignment_bytes =
        copy_alignment.copy_buffer_alignment_bytes.saturating_mul(2);
    cases.push(("copy buffer alignment", copy_alignment));
    let mut row_alignment = sufficient;
    row_alignment.copy_bytes_per_row_alignment =
        row_alignment.copy_bytes_per_row_alignment.saturating_mul(2);
    cases.push(("copy row alignment", row_alignment));

    for (name, budget) in cases {
        assert!(
            GpuClassBucketPlan::validate_adapter(&phenotype, &budget).is_err(),
            "accepted insufficient {name}"
        );
    }
}

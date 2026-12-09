use super::*;

#[test]
fn unavailable_gpu_returns_typed_error_instead_of_cpu_fallback() {
    let result = GpuClosedLoopBackend::new_with_factory(&UnavailableGpuFactory);
    assert!(matches!(
        result,
        Err(ScaffoldContractError::NeuralBackendUnavailable)
    ));
}

#[test]
fn software_adapter_is_rejected_without_device_request() {
    let factory = SoftwareAdapterGpuFactory::default();
    let result = GpuClosedLoopBackend::new_with_factory(&factory);
    assert!(matches!(
        result,
        Err(ScaffoldContractError::NeuralBackendUnavailable)
    ));
    assert_eq!(factory.device_request_count(), 0);
}

#[test]
fn timestamp_queries_are_a_required_gpu_capability() {
    assert_eq!(required_device_features(), wgpu::Features::TIMESTAMP_QUERY);
    assert_eq!(
        validate_required_device_features(wgpu::Features::empty()),
        Err(ScaffoldContractError::GpuTimestampQueryUnavailable)
    );
    assert_eq!(
        validate_required_device_features(wgpu::Features::TIMESTAMP_QUERY),
        Ok(())
    );
}

#[test]
fn stale_gpu_layout_is_rejected_before_slot_allocation() {
    let result = validate_required_gpu_layout_version(GPU_CLOSED_LOOP_LAYOUT_VERSION - 1);
    assert_eq!(result, Err(ScaffoldContractError::GpuLayoutMismatch));
}

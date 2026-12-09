//! Explicit software Vulkan for offline unit fixtures, never normal admission.
use super::*;

fn is_software_training_candidate(kind: wgpu::DeviceType, backend: wgpu::Backend) -> bool {
    kind == wgpu::DeviceType::Cpu && backend == wgpu::Backend::Vulkan
}

impl GpuClosedLoopBackend {
    /// Creates a device-backed OFFLINE TRAINING TEST fixture on a real CPU
    /// Vulkan adapter. Requires `gpu-tests`; never falls back to a physical
    /// adapter or Noop. Adapter/driver/features/limits remain truthful.
    ///
    /// The ordinary required-hardware factory is unchanged. Live brain
    /// admission/dispatch and world-restore staging reject this fixture.
    pub fn new_software_vulkan_training_test(
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        Self::new_software_vulkan_fixture(profile, false)
    }

    /// Explicit OFFLINE RUNTIME TEST only. Uses a truthful CPU Vulkan device to
    /// exercise fixed runtime/capture fixtures, never normal hardware admission.
    /// Available only with `gpu-tests`; callers must not use this constructor as
    /// gameplay fallback or report the result as hardware qualification.
    pub fn new_software_vulkan_runtime_test(
        profile: GpuRuntimeProfile,
    ) -> Result<Self, ScaffoldContractError> {
        Self::new_software_vulkan_fixture(profile, true)
    }

    fn new_software_vulkan_fixture(
        profile: GpuRuntimeProfile,
        runtime_fixture: bool,
    ) -> Result<Self, ScaffoldContractError> {
        profile.validate_contract()?;
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let required_features = required_device_features();
        let required_limits = required_device_limits();
        for adapter in adapters {
            let info = adapter.get_info();
            if !is_software_training_candidate(info.device_type, info.backend)
                || !required_limits.check_limits(&adapter.limits())
            {
                continue;
            }
            validate_required_device_features(adapter.features())?;
            let (device, queue) = WgpuDeviceFactory.request_device(
                &adapter,
                &wgpu::DeviceDescriptor {
                    label: Some(if runtime_fixture {
                        "alife-explicit-software-offline-runtime-test"
                    } else {
                        "alife-explicit-software-offline-training-test"
                    }),
                    required_features,
                    required_limits: required_limits.clone(),
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    trace: wgpu::Trace::Off,
                },
            )?;
            let lost = Arc::new(AtomicBool::new(false));
            let callback_lost = Arc::clone(&lost);
            device.set_device_lost_callback(move |_reason, _message| {
                callback_lost.store(true, Ordering::Release);
            });
            let hardware = build_hardware_receipt(
                &info,
                required_features,
                device.features(),
                &device.limits(),
            )?;
            let mut backend = Self::from_required_gpu(
                RequiredGpuDevice {
                    adapter,
                    device,
                    queue,
                    hardware,
                    lost,
                },
                profile,
            )?;
            backend.offline_software_training_test = !runtime_fixture;
            backend.offline_software_runtime_test = runtime_fixture;
            return Ok(backend);
        }
        Err(ScaffoldContractError::NeuralBackendUnavailable)
    }

    /// Marks test context, never a production-hardware qualification.
    pub const fn is_software_training_test(&self) -> bool {
        self.offline_software_training_test
    }

    /// Distinct from the restricted offline-training constructor. This marker
    /// survives restore staging and is never used to claim hardware admission.
    pub const fn is_software_runtime_test(&self) -> bool {
        self.offline_software_runtime_test
    }

    pub fn software_runtime_test_adapter_info(&self) -> Option<wgpu::AdapterInfo> {
        self.offline_software_runtime_test
            .then(|| self.adapter.get_info())
    }

    /// Actual adapter identity, including `DeviceType::Cpu`; never relabelled.
    pub fn software_training_test_adapter_info(&self) -> Option<wgpu::AdapterInfo> {
        self.offline_software_training_test
            .then(|| self.adapter.get_info())
    }
}

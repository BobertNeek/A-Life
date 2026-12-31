//! Explicit software Vulkan for offline unit fixtures, never normal admission.
use super::*;

impl GpuClosedLoopBackend {
    /// Creates a device-backed OFFLINE TRAINING TEST fixture on a real CPU Vulkan adapter.
    pub fn new_software_vulkan_training_test(profile: GpuRuntimeProfile) -> alife_core::ContractResult<Self> {
        Self::new_software_vulkan_fixture(profile, false)
    }

    /// Explicit OFFLINE RUNTIME TEST only. Uses a truthful CPU Vulkan device for fixed fixtures.
    pub fn new_software_vulkan_runtime_test(profile: GpuRuntimeProfile) -> alife_core::ContractResult<Self> {
        Self::new_software_vulkan_fixture(profile, true)
    }

    fn new_software_vulkan_fixture(
        profile: GpuRuntimeProfile,
        runtime_fixture: bool,
    ) -> alife_core::ContractResult<Self> {
        profile.validate_contract()?;
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let (required_features, required_limits) = (required_device_features(), required_device_limits());
        for adapter in adapters {
            let info = adapter.get_info();
            if info.device_type != wgpu::DeviceType::Cpu
                || info.backend != wgpu::Backend::Vulkan
                || !required_limits.check_limits(&adapter.limits())
            {
                continue;
            }
            validate_required_device_features(adapter.features())?;
            let label = if runtime_fixture {
                "alife-explicit-software-offline-runtime-test"
            } else {
                "alife-explicit-software-offline-training-test"
            };
            let (device, queue) = WgpuDeviceFactory.request_device(&adapter, &required_device_descriptor(label))?;
            let lost = Arc::new(AtomicBool::new(false));
            let callback_lost = Arc::clone(&lost);
            device.set_device_lost_callback(move |_, _| callback_lost.store(true, Ordering::Release));
            let hardware = build_hardware_receipt(&info, required_features, device.features(), &device.limits())?;
            let mut backend =
                Self::from_required_gpu(RequiredGpuDevice { adapter, device, queue, hardware, lost }, profile)?;
            backend.offline_software_training_test = !runtime_fixture;
            backend.offline_software_runtime_test = runtime_fixture;
            return Ok(backend);
        }
        Err(ERR_UNAVAIL)
    }

    /// Marks test context, never a production-hardware qualification.
    pub const fn is_software_training_test(&self) -> bool {
        self.offline_software_training_test
    }
}

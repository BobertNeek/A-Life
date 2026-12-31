//! GPU adapter admission and device probing.

use crate::closed_loop_runtime::{required_device_features, required_device_limits};

pub const P29_RUNTIME_SCHEMA_VERSION: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuRuntimeBackendKind {
    GpuAuthoritative,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuRuntimeHardwareProbe {
    pub schema_version: u16,
    pub requested_backend: GpuRuntimeBackendKind,
    pub adapter_available: bool,
    pub device_request_succeeded: bool,
    pub adapter_name: Option<String>,
    pub backend_api: Option<String>,
    pub adapter_type: Option<String>,
    pub vendor_id: Option<u32>,
    pub device_id: Option<u32>,
    pub driver: Option<String>,
    pub driver_info: Option<String>,
    pub required_storage_buffers_per_shader_stage: u32,
    pub adapter_storage_buffers_per_shader_stage: Option<u32>,
    pub error: Option<String>,
}

impl GpuRuntimeHardwareProbe {
    pub fn unavailable(requested_backend: GpuRuntimeBackendKind, error: impl Into<String>) -> Self {
        Self {
            schema_version: P29_RUNTIME_SCHEMA_VERSION,
            requested_backend,
            adapter_available: false,
            device_request_succeeded: false,
            adapter_name: None,
            backend_api: None,
            adapter_type: None,
            vendor_id: None,
            device_id: None,
            driver: None,
            driver_info: None,
            required_storage_buffers_per_shader_stage: required_storage_buffers(requested_backend),
            adapter_storage_buffers_per_shader_stage: None,
            error: Some(error.into()),
        }
    }

    pub const fn hardware_available(&self) -> bool {
        self.adapter_available && self.device_request_succeeded
    }

    fn from_adapter(
        requested_backend: GpuRuntimeBackendKind,
        info: wgpu::AdapterInfo,
        limits: wgpu::Limits,
        device_request_succeeded: bool,
        error: Option<String>,
    ) -> Self {
        Self {
            adapter_available: true,
            device_request_succeeded,
            adapter_name: Some(info.name),
            backend_api: Some(format!("{:?}", info.backend)),
            adapter_type: Some(format!("{:?}", info.device_type)),
            vendor_id: Some(info.vendor),
            device_id: Some(info.device),
            driver: Some(info.driver),
            driver_info: Some(info.driver_info),
            adapter_storage_buffers_per_shader_stage: Some(limits.max_storage_buffers_per_shader_stage),
            error,
            ..Self::unavailable(requested_backend, "")
        }
    }
}

pub fn probe_local_wgpu_runtime_for_graphics_backend(
    requested_backend: GpuRuntimeBackendKind,
    graphics_backend: &str,
) -> GpuRuntimeHardwareProbe {
    let backends = match graphics_backend.trim().to_ascii_lowercase().as_str() {
        "dx12" | "d3d12" => Some(wgpu::Backends::DX12),
        "vulkan" | "vk" => Some(wgpu::Backends::VULKAN),
        _ => None,
    };
    pollster::block_on(probe_local_wgpu_runtime_async(requested_backend, backends))
}

async fn probe_local_wgpu_runtime_async(
    requested_backend: GpuRuntimeBackendKind,
    backends: Option<wgpu::Backends>,
) -> GpuRuntimeHardwareProbe {
    let instance = match backends {
        Some(b) => {
            let mut d = wgpu::InstanceDescriptor::new_without_display_handle();
            d.backends = b;
            wgpu::Instance::new(d)
        }
        None => wgpu::Instance::default(),
    };
    let adapter = match instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
    {
        Ok(a) => a,
        Err(e) => {
            return GpuRuntimeHardwareProbe::unavailable(requested_backend, format!("wgpu adapter request failed: {e}"))
        }
    };
    let (info, limits) = (adapter.get_info(), adapter.limits());
    let req = required_device_limits();
    let error = if info.device_type == wgpu::DeviceType::Cpu || info.backend == wgpu::Backend::Noop {
        Some("gameplay requires a hardware GPU adapter".into())
    } else if !adapter.features().contains(required_device_features()) {
        Some("adapter does not support the timestamp queries required by gameplay".into())
    } else if !req.check_limits(&limits) {
        Some(format!(
            "adapter limits do not meet gameplay requirements (storage buffers per stage: {} required, {} available)",
            req.max_storage_buffers_per_shader_stage, limits.max_storage_buffers_per_shader_stage,
        ))
    } else {
        None
    };
    if error.is_some() {
        return GpuRuntimeHardwareProbe::from_adapter(requested_backend, info, limits, false, error);
    }
    let (ok, err) = match adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("alife-local-gpu-runtime-probe-device"),
            required_features: required_device_features(),
            required_limits: req,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        })
        .await
    {
        Ok(_) => (true, None),
        Err(e) => (false, Some(format!("wgpu device request failed: {e}"))),
    };
    GpuRuntimeHardwareProbe::from_adapter(requested_backend, info, limits, ok, err)
}

pub fn required_storage_buffers(_backend: GpuRuntimeBackendKind) -> u32 {
    required_device_limits().max_storage_buffers_per_shader_stage
}

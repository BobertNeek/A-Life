use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone)]
struct NativeError(String, Option<Box<NativeError>>);
impl fmt::Display for NativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl Error for NativeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.1.as_deref().map(|error| error as &dyn Error)
    }
}
fn native_error() -> NativeError {
    NativeError(
        "device initialization failed".into(),
        Some(Box::new(NativeError(
            "HRESULT 0x8007000E private driver text".into(),
            None,
        ))),
    )
}
fn context(backend: wgpu::Backend) -> AdapterContext {
    AdapterContext::from_info(&wgpu::AdapterInfo {
        name: "private@example.invalid secret-name 192.168.1.1".into(),
        backend,
        vendor: 0x10de,
        device: 0x1234,
        device_type: wgpu::DeviceType::DiscreteGpu,
        device_pci_bus_id: "private pci".into(),
        driver: "private driver".into(),
        driver_info: "private driver info".into(),
        subgroup_min_size: 32,
        subgroup_max_size: 32,
        transient_saves_memory: false,
    })
}
#[test]
fn request_failure_preserves_the_legacy_error_and_structured_context() {
    for backend in [
        wgpu::Backend::Vulkan,
        wgpu::Backend::Dx12,
        wgpu::Backend::Metal,
    ] {
        let error = native_error();
        let legacy: Result<(), _> =
            Err(error.clone()).map_err(|_| ScaffoldContractError::NeuralBackendUnavailable);
        let mut records = Vec::new();
        let result = request_device_result::<()>(
            Err(error),
            || context(backend),
            "alife-required-closed-loop-device",
            |record| records.push(record),
        );
        assert_eq!(result, legacy);
        assert_eq!(
            records,
            [DiagnosticRecord {
                context: context(backend),
                event: Event::Request {
                    role: DeviceRole::RequiredClosedLoop,
                    detail: RequestDetail::Other,
                }
            }]
        );
        assert_eq!(records[0].line(), format!("gpu_device_failure backend={backend:?} vendor=0x10de device=0x1234 stage=request_device role=required_closed_loop kind=other"));
    }
}

#[test]
fn callback_sets_fail_stop_before_emission_and_destruction_stays_quiet() {
    let lost = AtomicBool::new(false);
    let mut records = Vec::new();
    device_lost(
        &lost,
        context(wgpu::Backend::Dx12),
        wgpu::DeviceLostReason::Unknown,
        |record| {
            assert!(lost.load(Ordering::Acquire));
            records.push(record);
        },
    );
    assert_eq!(records[0].line(), "gpu_device_failure backend=Dx12 vendor=0x10de device=0x1234 stage=device_lost reason=Unknown");
    let destroyed = AtomicBool::new(false);
    device_lost(
        &destroyed,
        context(wgpu::Backend::Vulkan),
        wgpu::DeviceLostReason::Destroyed,
        |_| panic!("normal destruction stays quiet"),
    );
    assert!(destroyed.load(Ordering::Acquire));
}

#[test]
fn records_have_fixed_storage_and_bounded_structured_output() {
    assert!(std::mem::size_of::<DiagnosticRecord>() <= 128);
    let record = DiagnosticRecord {
        context: AdapterContext {
            backend: wgpu::Backend::BrowserWebGpu,
            vendor: u32::MAX,
            device: u32::MAX,
        },
        event: Event::Request {
            role: DeviceRole::OfflineSoftwareTest,
            detail: RequestDetail::Limit {
                name: "max_storage_buffers_per_shader_stage",
                requested: u64::MAX,
                allowed: u64::MAX - 1,
            },
        },
    };
    let line = record.line();
    assert!(line.len() <= 512);
    assert!(!line.chars().any(char::is_control));
}

#[test]
fn diagnostic_sink_closed_pipe_does_not_change_exit_status() {
    use std::{
        io::{Read, Write},
        process::{Command, Stdio},
    };
    const CHILD: &str = "ALIFE_STARTUP_DIAGNOSTICS_CLOSED_STDERR_CHILD";
    if let Some(mode) = std::env::var_os(CHILD) {
        let mode = mode.to_str().unwrap();
        prepare();
        let mut ready = [0];
        std::io::stdin().read_exact(&mut ready).unwrap();
        let count = if mode == "burst" { 128 } else { 1 };
        if mode != "loss" {
            for _ in 0..count {
                assert_eq!(
                    request_device_result::<()>(
                        Err(native_error()),
                        || context(wgpu::Backend::Dx12),
                        "other",
                        emit
                    ),
                    Err(ScaffoldContractError::NeuralBackendUnavailable)
                );
            }
            println!("REQUEST_RETURNED");
        }
        if mode != "request" {
            let lock = std::sync::Mutex::new(());
            let guard = lock.lock().unwrap();
            let lost = AtomicBool::new(false);
            for _ in 0..count {
                device_lost(
                    &lost,
                    context(wgpu::Backend::Dx12),
                    wgpu::DeviceLostReason::Unknown,
                    emit,
                );
            }
            assert!(lost.load(Ordering::Acquire));
            drop(guard);
            assert!(lock.try_lock().is_ok());
            println!("LOSS_FLAG_SET_CALLBACK_LOCK_RELEASED");
        }
        println!("NORMAL_RESULT");
        std::io::stdout().flush().unwrap();
        if mode == "capture" {
            // Keep the child alive until the parent has read a real worker
            // record. Shutdown intentionally does not wait for diagnostics.
            std::io::stdin().read_exact(&mut ready).unwrap();
        }
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "startup_diagnostics::tests::diagnostic_sink_closed_pipe_does_not_change_exit_status",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take().unwrap());
    child.stdin.take().unwrap().write_all(&[1]).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "child exit: {:?}", output.status);
    assert!(String::from_utf8(output.stdout)
        .unwrap()
        .contains("NORMAL_RESULT"));
}

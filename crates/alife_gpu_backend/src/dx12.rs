//! Use an existing DXC installation without changing the process DLL search path.

use std::path::{Path, PathBuf};

/// Prefer the compiler shipped beside the executable, then the newest installed
/// Windows SDK. The wgpu dynamic loader can also find a compiler on PATH.
pub fn installed_dx12_compiler() -> Option<wgpu::Dx12Compiler> {
    let dll = std::env::current_exe().ok().map(|p| p.with_file_name("dxcompiler.dll"));
    let path = dll.filter(|p| p.is_file()).or_else(|| {
        let kits = PathBuf::from(std::env::var_os("ProgramFiles(x86)")?).join("Windows Kits/10/bin");
        sdk_compiler(&kits)
    })?;
    Some(wgpu::Dx12Compiler::DynamicDxc { dxc_path: path.to_str()?.to_owned() })
}

fn sdk_compiler(kits: &Path) -> Option<PathBuf> {
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x64",
        "aarch64" => "arm64",
        "x86" => "x86",
        _ => return None,
    };
    if !kits.is_absolute() {
        return None;
    }
    std::fs::read_dir(kits)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let parts = name.to_str()?.split('.').map(str::parse).collect::<Result<Vec<_>, _>>().ok()?;
            let version: [u32; 4] = parts.try_into().ok()?;
            let path = entry.path().join(arch).join("dxcompiler.dll");
            path.is_file().then_some((version, path))
        })
        .max_by_key(|(version, _)| *version)
        .map(|(_, path)| path)
}

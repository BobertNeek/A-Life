use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use alife_tools::benchmark::gpu_closed_loop::{
    adapter_identity_digest, canonical_performance_targets_v1, is_lower_hex_oid, load_benchmark_manifest,
    load_performance_targets, run_single_benchmark_row, GpuBenchmarkError, GpuClosedLoopBenchmarkManifest,
    GpuClosedLoopBenchmarkProtocolV1, GpuClosedLoopBenchmarkRow, GpuPerformanceTargetRowV1,
};

type DynErr = Box<dyn std::error::Error>;
const CLASSES: [(u16, &str); 3] = [(1, "n512"), (2, "n1024"), (3, "n2048")];
const PROFILES: [(u16, &str); 2] = [(1, "privileged-affordance-v1"), (2, "grounded-object-slots-v1")];

struct BenchmarkStagingDirectory(PathBuf);
impl Drop for BenchmarkStagingDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn main() -> Result<(), DynErr> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(path) = value_after(&args, "--write-canonical-targets") {
        return atomic_write_json(Path::new(path), &canonical_performance_targets_v1());
    }
    if let Some(path) = value_after(&args, "--validate") {
        let targets = match value_after(&args, "--targets") {
            Some(p) => load_performance_targets(p)?,
            None => canonical_performance_targets_v1(),
        };
        load_benchmark_manifest(path, &targets)?;
        println!("validated {path}");
        return Ok(());
    }
    if args.iter().any(|a| a == "--single-row") {
        return run_private_single_row(&args);
    }
    if value_after(&args, "--backend") == Some("gpu-closed-loop") {
        return run_gpu_matrix(&args);
    }
    Err("usage: benchmark_tiers --backend gpu-closed-loop --targets PATH --classes n512,n1024,n2048 --sensor-profiles privileged-affordance-v1,grounded-object-slots-v1 --populations 1,10,50,100,250,500 [--base-seed 4404] --output PATH | --write-canonical-targets PATH | --validate PATH [--targets PATH]".into())
}

fn run_private_single_row(args: &[String]) -> Result<(), DynErr> {
    if args.iter().filter(|a| *a == "--single-row").count() != 1
        || args.iter().any(|a| {
            matches!(a.as_str(), "--output" | "--classes" | "--sensor-profiles" | "--populations" | "--base-seed")
        })
    {
        return Err(GpuBenchmarkError::Contract(
            "private benchmark mode accepts exactly one row key and no matrix output",
        )
        .into());
    }
    let targets = load_performance_targets(required_single_value(args, "--targets")?)?;
    let key = (
        parse_from(&CLASSES, required_single_value(args, "--class")?, "unknown benchmark class")?,
        parse_from(&PROFILES, required_single_value(args, "--sensor-profile")?, "unknown benchmark sensor profile")?,
        required_single_value(args, "--population")?.parse::<u32>()?,
    );
    let target = targets
        .rows
        .iter()
        .copied()
        .find(|t| t.key() == key)
        .ok_or(GpuBenchmarkError::Contract("private benchmark row is not in the target matrix"))?;
    let row = run_single_benchmark_row(target)?;
    atomic_write_json(Path::new(required_single_value(args, "--row-output")?), &row)
}

fn run_gpu_matrix(args: &[String]) -> Result<(), DynErr> {
    let targets_path = PathBuf::from(required_value(args, "--targets")?);
    let targets = load_performance_targets(&targets_path)?;
    let requested = requested_targets(args, &targets.rows)?;
    if requested.is_empty() {
        return Err(GpuBenchmarkError::Contract(
            "no benchmark targets match the requested classes, profiles and populations",
        )
        .into());
    }
    if value_after(args, "--base-seed").is_some_and(|s| s.parse::<u64>().ok() != Some(4_404)) {
        return Err(GpuBenchmarkError::Contract("benchmark protocol uses base seed 4404").into());
    }
    let output = PathBuf::from(required_value(args, "--output")?);
    let (git_commit, source_tree_digest) = clean_git_provenance()?;
    let staging = output.with_extension(format!("staging-{}", std::process::id()));
    if let Some(p) = staging.parent() {
        fs::create_dir_all(p)?;
    }
    fs::create_dir(&staging)?;
    let _cleanup = BenchmarkStagingDirectory(staging.clone());
    let exe = std::env::current_exe()?;
    let protocol = GpuClosedLoopBenchmarkProtocolV1::canonical();
    let mut rows = Vec::with_capacity(requested.len());
    for (i, target) in requested.iter().enumerate() {
        let row_path = staging.join(format!("row-{i:02}.json"));
        let status = Command::new(&exe)
            .args(["--single-row", "--targets"])
            .arg(&targets_path)
            .args(["--class", slug_from(&CLASSES, target.class_id_raw, "unknown benchmark class")?])
            .args([
                "--sensor-profile",
                slug_from(&PROFILES, target.sensor_profile_id_raw, "unknown benchmark sensor profile")?,
            ])
            .args(["--population", &target.population.to_string()])
            .arg("--row-output")
            .arg(&row_path)
            .stdin(Stdio::null())
            .status()?;
        if !status.success() {
            return Err(GpuBenchmarkError::ContractDetail(format!(
                "private benchmark child failed for {:?}",
                target.key()
            ))
            .into());
        }
        let row: GpuClosedLoopBenchmarkRow = serde_json::from_slice(&fs::read(&row_path)?)?;
        row.validate(&protocol, target)?;
        rows.push(row);
    }
    let (mut observed, mut adapter) = (None, None);
    for row in &rows {
        if let Some(ra) = &row.environment.adapter {
            let id = adapter_identity_digest(ra)?;
            if observed.is_some_and(|exp| exp != id) {
                return Err(GpuBenchmarkError::Contract("benchmark children used different adapters").into());
            }
            if observed.is_none() {
                observed = Some(id);
                adapter = Some(ra.clone());
            }
        }
    }
    let mut manifest = GpuClosedLoopBenchmarkManifest {
        schema_version: 1,
        git_commit,
        source_tree_digest,
        adapter,
        adapter_identity_digest_or_zero: observed.unwrap_or([0; 4]),
        protocol,
        rows,
        manifest_digest: [0; 4],
    };
    manifest.seal_digest()?;
    manifest.validate(&targets)?;
    atomic_write_json(&output, &manifest)?;
    println!("{}", output.display());
    Ok(())
}

fn requested_targets(
    args: &[String],
    targets: &[GpuPerformanceTargetRowV1],
) -> Result<Vec<GpuPerformanceTargetRowV1>, DynErr> {
    let classes: Vec<u16> = required_value(args, "--classes")?
        .split(',')
        .map(|s| parse_from(&CLASSES, s, "unknown benchmark class"))
        .collect::<Result<_, _>>()?;
    let profiles: Vec<u16> = required_value(args, "--sensor-profiles")?
        .split(',')
        .map(|s| parse_from(&PROFILES, s, "unknown benchmark sensor profile"))
        .collect::<Result<_, _>>()?;
    let pops: Vec<u32> = required_value(args, "--populations")?.split(',').map(str::parse).collect::<Result<_, _>>()?;
    let mut req = Vec::new();
    for &c in &classes {
        for &p in &profiles {
            for &pop in &pops {
                let key = (c, p, pop);
                let t = targets.iter().find(|t| t.key() == key).ok_or_else(|| {
                    GpuBenchmarkError::ContractDetail(format!("no configured benchmark target for {key:?}"))
                })?;
                req.push(*t);
            }
        }
    }
    req.sort_unstable();
    req.dedup();
    Ok(req)
}

fn clean_git_provenance() -> Result<(String, String), DynErr> {
    let st = Command::new("git").args(["status", "--short"]).output()?;
    if !st.status.success() || !st.stdout.is_empty() {
        return Err(GpuBenchmarkError::Contract("benchmark evidence requires a clean committed source tree").into());
    }
    let git_out = |args: &[&str]| -> Result<String, DynErr> {
        let out = Command::new("git").args(args).output()?;
        if !out.status.success() {
            return Err(GpuBenchmarkError::Contract("Git provenance command failed").into());
        }
        Ok(String::from_utf8(out.stdout)?.trim().to_string())
    };
    let (commit, tree) = (git_out(&["rev-parse", "HEAD"])?, git_out(&["rev-parse", "HEAD^{tree}"])?);
    if !is_lower_hex_oid(&commit) || !is_lower_hex_oid(&tree) {
        return Err(GpuBenchmarkError::Contract("Git provenance is not a strict object ID").into());
    }
    Ok((commit, tree))
}

fn atomic_write_json<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), DynErr> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let temp = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
    let res = (|| -> Result<(), DynErr> {
        file.write_all(&serde_json::to_vec_pretty(value)?)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(e) = res.and_then(|()| atomic_replace(&temp, path).map_err(Into::into)) {
        let _ = fs::remove_file(&temp);
        return Err(e);
    }
    Ok(())
}

#[cfg(not(windows))]
fn atomic_replace(temp: &Path, path: &Path) -> std::io::Result<()> {
    fs::rename(temp, path)
}

#[cfg(windows)]
fn atomic_replace(temp: &Path, path: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH};
    let wide = |p: &Path| p.as_os_str().encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (src, dst) = (wide(temp), wide(path));
    // SAFETY: owned NUL-terminated UTF-16 buffers live for the duration of MoveFileExW.
    if unsafe { MoveFileExW(src.as_ptr(), dst.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) } == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn parse_from(table: &[(u16, &str)], s: &str, err: &'static str) -> Result<u16, GpuBenchmarkError> {
    table.iter().find(|&&(_, name)| name == s).map(|&(id, _)| id).ok_or(GpuBenchmarkError::Contract(err))
}
fn slug_from<'a>(table: &[(u16, &'a str)], id: u16, err: &'static str) -> Result<&'a str, GpuBenchmarkError> {
    table.iter().find(|&&(k, _)| k == id).map(|&(_, name)| name).ok_or(GpuBenchmarkError::Contract(err))
}
fn value_after<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].as_str())
}
fn required_value<'a>(args: &'a [String], flag: &'static str) -> Result<&'a str, GpuBenchmarkError> {
    value_after(args, flag).ok_or(GpuBenchmarkError::Contract(flag))
}
fn required_single_value<'a>(args: &'a [String], flag: &'static str) -> Result<&'a str, GpuBenchmarkError> {
    let mut vals = args.windows(2).filter(|w| w[0] == flag).map(|w| w[1].as_str());
    let first = vals.next().ok_or(GpuBenchmarkError::Contract(flag))?;
    if vals.next().is_some() {
        return Err(GpuBenchmarkError::Contract("private benchmark row flag is duplicated"));
    }
    Ok(first)
}

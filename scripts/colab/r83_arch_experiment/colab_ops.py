"""Colab build, GPU setup, calibration, incremental backup, and resumable sharded execution helpers.

Uses the local working-tree snapshot (never requires remote git push) and transfers
the R83 checkpoint strictly to ephemeral VM RAM (/dev/shm) over authenticated Colab SSH.
Never mounts Drive, never publishes private checkpoints, tracks active sessions for
reliable shutdown (stopping only our own session), and incrementally backs up completed
trial JSONs during long stages so VM timeouts cannot cost hours of work.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_KEY_LOCK = threading.Lock()
_FS_LOCK = threading.Lock()

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "target" / "colab"
DEFAULT_EXP_DIR = ROOT / "target" / "r83-arch-experiment"
DEFAULT_LAB_DIR = Path(r"D:\Qualia-Local-Lab-20261128\runs\R83-arch-experiment-20261222")
DEFAULT_CHECKPOINT = Path(r"D:\Qualia-Local-Lab-20261128\source\R83\Current.alife-checkpoint")
EXPECTED_R83_SHA256 = analyze.EXPECTED_R83_SHA256

SOURCE_PATHS = [
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".cargo",
    "crates",
    "assets",
]

REMOTE_SETUP_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
mkdir -p /content/work/alife-tmp /content/work/out /content/work/jobs /content/work/logs

case "$1" in
build)
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
        build-essential pkg-config lld cmake clang libclang-dev >/content/packages.log || {
            tail -40 /content/packages.log >&2; exit 1;
        }
    if [ ! -f "$HOME/.cargo/env" ]; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
            sh -s -- -y --default-toolchain none --profile minimal
    fi
    source "$HOME/.cargo/env"
    cd /content/alife
    export CARGO_PROFILE_RELEASE_STRIP=debuginfo
    export RUSTFLAGS="-C link-arg=-fuse-ld=lld"
    cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin r83_arch_experiment
    ls -lh target/release/r83_arch_experiment
    ;;
setup-gpu)
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    major="${driver%%.*}"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    nproc
    free -h
    df -h /dev/shm
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends \
        libvulkan1 vulkan-tools libx11-6 libxext6 libxcb1 >/content/packages.log || {
            tail -40 /content/packages.log >&2; exit 1;
        }
    mkdir -p /content/work
    python3 - "$driver" "$major" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

driver, major = sys.argv[1], sys.argv[2]
icd_path = Path("/tmp/nvidia_real_icd.json")
env_path = Path("/content/work/vulkan_env.sh")

def probe(so_path: Path, ld_path: str | None) -> tuple[bool, str]:
    real_so = so_path.resolve()
    icd = {"file_format_version": "1.0.0", "ICD": {"library_path": str(real_so), "api_version": "1.4.0"}}
    icd_path.write_text(json.dumps(icd))
    env = os.environ.copy()
    if ld_path:
        env["LD_LIBRARY_PATH"] = ld_path
    else:
        env.pop("LD_LIBRARY_PATH", None)
    env["VK_DRIVER_FILES"] = str(icd_path)
    env["VK_ICD_FILENAMES"] = str(icd_path)
    r = subprocess.run(["vulkaninfo", "--summary"], env=env, capture_output=True, text=True)
    out = r.stdout + "\n" + r.stderr
    ok = (r.returncode == 0) and any(k in out for k in ("NVIDIA", "Tesla", "L4", "A100", "H100", "RTX"))
    return ok, out

candidates: list[tuple[Path, str | None]] = []
exact_64 = Path(f"/usr/lib64-nvidia/libGLX_nvidia.so.{driver}")
if exact_64.exists():
    candidates.append((exact_64, "/usr/lib64-nvidia"))
for p in sorted(Path("/usr/lib/x86_64-linux-gnu").glob("libGLX_nvidia.so*")):
    candidates.append((p, None))

chosen = None
last_out = ""
for so_p, ld_p in candidates:
    ok, out = probe(so_p, ld_p)
    last_out = out
    if ok:
        chosen = (so_p.resolve(), ld_p)
        break

if chosen is None:
    subprocess.run(
        ["apt-get", "install", "-y", "-qq", "--no-install-recommends", f"libnvidia-gl-{major}"],
        check=False,
    )
    for p in sorted(Path("/usr/lib/x86_64-linux-gnu").glob("libGLX_nvidia.so*")):
        ok, out = probe(p, None)
        last_out = out
        if ok:
            chosen = (p.resolve(), None)
            break

if chosen is None:
    print("FATAL: Vulkan NVIDIA ICD failed to initialize:", file=sys.stderr)
    print(last_out[-2000:], file=sys.stderr)
    sys.exit(1)

so_real, ld_p = chosen
icd = {"file_format_version": "1.0.0", "ICD": {"library_path": str(so_real), "api_version": "1.4.0"}}
icd_path.write_text(json.dumps(icd))
lines = [
    f'export VK_DRIVER_FILES="{icd_path}"',
    f'export VK_ICD_FILENAMES="{icd_path}"',
]
if ld_p:
    lines.append(f'export LD_LIBRARY_PATH="{ld_p}"')
else:
    lines.append("unset LD_LIBRARY_PATH")
env_path.write_text("\n".join(lines) + "\n")
print("VERIFIED VULKAN ICD:", icd, "LD_LIBRARY_PATH:", ld_p)
for line in last_out.splitlines():
    if any(k in line for k in ("deviceName", "driverVersion", "driverInfo", "apiVersion")):
        print(" ", line.strip())
PY
    chmod +x /content/work/r83_arch_experiment
    ;;
*)
    echo "Unknown mode: $1" >&2
    exit 2
    ;;
esac
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


SKIP_SUBSTRINGS = (
    "/target/",
    "__pycache__",
    "crates/alife_world/tests/fixtures/",
)
SKIP_ASSET_EXTS = {".glb", ".gltf", ".blend", ".png", ".jpg", ".jpeg", ".ktx2", ".wav", ".ogg", ".mp3", ".bin"}


def _include_workspace_file(rel_posix: str) -> bool:
    for s in SKIP_SUBSTRINGS:
        if s in rel_posix:
            return False
    if rel_posix.startswith("crates/alife_game_app/assets/"):
        if Path(rel_posix).suffix.lower() in SKIP_ASSET_EXTS:
            return False
    return True


def source_snapshot_hash() -> str:
    h = hashlib.sha256(b"r83-arch-experiment-linux-release-v2\n")
    for rel in SOURCE_PATHS:
        p = ROOT / rel
        if p.is_file():
            h.update(rel.encode() + b"\0" + sha256_file(p).encode() + b"\n")
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    rel_child = child.relative_to(ROOT).as_posix()
                    if not _include_workspace_file(rel_child):
                        continue
                    h.update(rel_child.encode() + b"\0" + sha256_file(child).encode() + b"\n")
    return h.hexdigest()[:20]


def make_source_tarball(dest: Path) -> None:
    with tarfile.open(dest, "w:gz", compresslevel=1) as tf:
        for rel in SOURCE_PATHS:
            src = ROOT / rel
            if not src.exists():
                continue
            if src.is_file():
                tf.add(src, arcname=rel)
            else:
                for child in sorted(src.rglob("*")):
                    if child.is_file():
                        rel_child = child.relative_to(ROOT).as_posix()
                        if not _include_workspace_file(rel_child):
                            continue
                        tf.add(child, arcname=rel_child)


def ssh_cmd(session_name: str, key_path: Path, *, force: bool = False) -> list[str]:
    cmd = ["colab", "ssh", "-s", session_name, "-i", str(key_path)]
    if force:
        cmd.append("--force")
    cmd.append("--")
    return cmd


def run_ssh(
    session_name: str,
    key_path: Path,
    command: str,
    *,
    stdin_path: Path | None = None,
    capture: bool = False,
    retries: int = 4,
    timeout: int | None = 120,
) -> sp.CompletedProcess:
    for attempt in range(retries):
        cmd = [*ssh_cmd(session_name, key_path, force=(attempt > 0)), command]
        try:
            if stdin_path is not None:
                with stdin_path.open("rb") as fin:
                    res = sp.run(cmd, stdin=fin, stdout=sp.PIPE if capture else None, check=True, timeout=timeout)
            else:
                res = sp.run(cmd, stdin=sp.DEVNULL, stdout=sp.PIPE if capture else None, check=True, timeout=timeout)
            time.sleep(1.5)
            return res
        except (sp.CalledProcessError, sp.TimeoutExpired) as exc:
            rc = getattr(exc, "returncode", -1)
            if attempt + 1 == retries or (retries == 1 and rc not in (255, -1)):
                raise
            wait_s = 5 * (attempt + 1)
            print(f"[ssh] err={rc}; retrying in {wait_s}s ({attempt + 1}/{retries})...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError("unreachable")


def receive_gzip(session_name: str, key_path: Path, remote_cmd: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    for attempt in range(3):
        try:
            with partial.open("wb") as out:
                sp.run(
                    [*ssh_cmd(session_name, key_path, force=(attempt > 0)), remote_cmd],
                    stdout=out,
                    stdin=sp.DEVNULL,
                    check=True,
                    timeout=300,
                )
            with gzip.open(partial, "rb") as f:
                if not f.read(1):
                    raise EOFError("Empty gzip stream")
                while f.read(1024 * 1024):
                    pass
            partial.replace(dest)
            return
        except (sp.CalledProcessError, EOFError, gzip.BadGzipFile):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def ensure_key(key_dir: Path) -> Path:
    with _KEY_LOCK:
        key_dir.mkdir(parents=True, exist_ok=True)
        key = key_dir / "colab_ed25519"
        if not key.exists():
            sp.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", str(key), "-N", ""], check=True)
        return key


def _atomic_write_bytes(target: Path, raw: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tok = f"{os.getpid()}_{threading.get_ident()}_{secrets.token_hex(3)}"
    tmp = target.with_name(f"{target.name}.tmp.{tok}")
    tmp.write_bytes(raw)
    for attempt in range(5):
        try:
            tmp.replace(target)
            return
        except PermissionError:
            if attempt == 4:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.1 * (attempt + 1))


def _atomic_write_json(target: Path, payload: Any) -> None:
    _atomic_write_bytes(target, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def adapter_slug(adapter_name: str | None) -> str:
    if not adapter_name:
        return "gpu"
    s = adapter_name.lower()
    if "h100" in s:
        return "h100"
    if "a100" in s:
        return "a100"
    if "l4" in s:
        return "l4"
    if "g4" in s or "rtx" in s:
        return "g4"
    if "t4" in s:
        return "t4"
    return re.sub(r"[^a-z0-9]+", "", s)[:12] or "gpu"


def get_colab_usage() -> dict[str, Any]:
    res = sp.run(["colab", "usage"], capture_output=True, text=True, check=False, timeout=30)
    txt = (res.stdout or "") + "\n" + (res.stderr or "")
    out: dict[str, Any] = {"raw": txt.strip()}
    m_bal = re.search(r"Current balance:\s*([0-9.]+)", txt)
    m_rate = re.search(r"Usage rate:\s*([0-9.]+)", txt)
    m_act = re.search(r"Active assignments:\s*(\d+)", txt)
    if m_bal:
        out["balance_cu"] = float(m_bal.group(1))
    if m_rate:
        out["usage_rate_cu_hr"] = float(m_rate.group(1))
    if m_act:
        out["active_assignments"] = int(m_act.group(1))
    return out


def build_linux_binary(force: bool = False) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    key_hash = source_snapshot_hash()
    cached = CACHE / f"r83_arch_experiment-{key_hash}.gz"
    if cached.exists() and not force:
        print(f"Using cached Linux binary: {cached}", flush=True)
        return cached

    with tempfile.TemporaryDirectory(prefix="r83-build-") as tmp_s:
        tmp = Path(tmp_s)
        key = ensure_key(tmp)
        src_tar = tmp / "src.tar.gz"
        print("Packing local Rust workspace snapshot...", flush=True)
        make_source_tarball(src_tar)
        setup_sh = tmp / "setup.sh"
        setup_sh.write_bytes(REMOTE_SETUP_SCRIPT.encode("utf-8"))
        upload = tmp / "upload.tar"
        with tarfile.open(upload, "w") as tf:
            tf.add(src_tar, arcname="src.tar.gz")
            tf.add(setup_sh, arcname="setup.sh")

        name = "alife-bld-" + secrets.token_hex(4)
        print(f"Allocating high-mem CPU Colab VM {name} for Linux release build...", flush=True)
        sp.run(["colab", "new", "-s", name, "--high-mem"], check=True)
        try:
            print(f"Uploading {upload.stat().st_size / 1e6:.1f} MB and compiling...", flush=True)
            run_ssh(
                name,
                key,
                "set -e; tar xf -; mkdir -p /content/alife; tar xzf src.tar.gz -C /content/alife; bash setup.sh build",
                stdin_path=upload,
                retries=1,
                timeout=900,
            )
            print("Downloading compiled Linux binary...", flush=True)
            receive_gzip(name, key, "gzip -1c /content/alife/target/release/r83_arch_experiment", cached)
            print(f"Cached Linux binary at {cached} ({cached.stat().st_size / 1e6:.1f} MB gz)", flush=True)
        finally:
            print(f"Stopping build VM {name}...", flush=True)
            sp.run(["colab", "stop", "-s", name], check=False)
    return cached


def probe_remote_hardware(session_name: str, key_path: Path) -> dict[str, Any]:
    cmd = (
        "gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1); "
        "cpus=$(nproc); "
        "mem_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo); "
        "cpu_model=$(awk -F': ' '/model name/ {print $2; exit}' /proc/cpuinfo); "
        "ckpt_ok=0; [ -f /dev/shm/r83.alife-checkpoint ] && ckpt_ok=1; "
        "bin_ok=0; [ -x /content/work/r83_arch_experiment ] && bin_ok=1; "
        "echo \"GPU=$gpu\"; echo \"CPUS=$cpus\"; echo \"MEM_KB=$mem_kb\"; "
        "echo \"CPU_MODEL=$cpu_model\"; echo \"CKPT_OK=$ckpt_ok\"; echo \"BIN_OK=$bin_ok\""
    )
    res = run_ssh(session_name, key_path, cmd, capture=True, retries=3, timeout=60)
    kv = {}
    for line in res.stdout.decode("utf-8", errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    gpu_parts = [p.strip() for p in kv.get("GPU", "").split(",")]
    adapter = gpu_parts[0] if gpu_parts and gpu_parts[0] else None
    vram_total = gpu_parts[1] if len(gpu_parts) > 1 else None
    driver = gpu_parts[2] if len(gpu_parts) > 2 else None
    return {
        "adapter_name": adapter,
        "adapter_slug": adapter_slug(adapter),
        "vram_total": vram_total,
        "driver_version": driver,
        "nproc": int(kv.get("CPUS", "0") or 0),
        "mem_gb": round(int(kv.get("MEM_KB", "0") or 0) / (1024 * 1024), 1),
        "cpu_model": kv.get("CPU_MODEL", ""),
        "ckpt_present": kv.get("CKPT_OK") == "1",
        "binary_present": kv.get("BIN_OK") == "1",
    }


def check_session_alive(state_file: Path) -> tuple[bool, dict[str, Any]]:
    if not state_file.exists():
        return False, {}
    try:
        info = json.loads(state_file.read_text(encoding="utf-8"))
        hw = probe_remote_hardware(info["session"], Path(info["key"]))
        if not (hw.get("ckpt_present") and hw.get("binary_present")):
            return False, info
        info["hardware"] = hw
        _atomic_write_json(state_file, info)
        return True, info
    except Exception:
        return False, {}


def inspect_remote_stage_jobs(session_name: str, key_path: Path, stage_name: str) -> list[dict[str, Any]]:
    """Read the queued job specs from an already-dispatched remote stage so parallel workers
    never duplicate in-flight work."""
    cmd = (
        f"python3 -c \"import glob, json; "
        f"out=[]; "
        f"[out.extend(json.load(open(f))) for f in sorted(glob.glob('/content/work/jobs/{stage_name}/shard_*.json'))]; "
        f"print(json.dumps(out))\""
    )
    res = run_ssh(session_name, key_path, cmd, capture=True, retries=3, timeout=60)
    txt = res.stdout.decode("utf-8", errors="replace").strip()
    if not txt:
        return []
    return json.loads(txt)


def check_remote_stage_active(session_name: str, key_path: Path, stage_name: str) -> tuple[bool, str, int]:
    """Return (is_alive, exit_code_str, done_count) for a remote stage."""
    cmd = (
        f"done=$(ls -1 /content/work/out/{stage_name}/*.json 2>/dev/null | wc -l); "
        f"pid=$(cat /content/work/logs/{stage_name}/driver.pid 2>/dev/null || echo 0); "
        f"alive=0; if [ \"$pid\" -gt 0 ] && kill -0 \"$pid\" 2>/dev/null; then alive=1; fi; "
        f"rc=$(cat /content/work/logs/{stage_name}/exit_code.txt 2>/dev/null || echo NONE); "
        f"echo \"STATE alive=$alive rc=$rc done=$done\""
    )
    res = run_ssh(session_name, key_path, cmd, capture=True, retries=3, timeout=60)
    out = res.stdout.decode("utf-8", errors="replace")
    m_a = re.search(r"alive=(\d+)", out)
    m_rc = re.search(r"rc=(\S+)", out)
    m_d = re.search(r"done=(\d+)", out)
    return (
        bool(m_a and m_a.group(1) == "1"),
        m_rc.group(1) if m_rc else "NONE",
        int(m_d.group(1)) if m_d else 0,
    )


def start_gpu_session(
    gpu: str,
    binary_gz: Path,
    checkpoint: Path,
    state_file: Path,
    high_mem: bool = False,
) -> dict[str, Any]:
    ckpt_sha = sha256_file(checkpoint)
    if ckpt_sha != EXPECTED_R83_SHA256:
        raise ValueError(f"R83 checkpoint SHA256 mismatch: {ckpt_sha} != {EXPECTED_R83_SHA256}")

    key = ensure_key(state_file.parent / "ssh")
    name = f"alife-exp-{secrets.token_hex(4)}"
    new_args = ["colab", "new", "-s", name, "--gpu", gpu]
    if high_mem or gpu in ("T4", "A100"):
        new_args.append("--high-mem")
    print(f"Allocating Colab GPU session {name} ({gpu}, high_mem={'--high-mem' in new_args})...", flush=True)
    sp.run(new_args, check=True)
    info: dict[str, Any] = {
        "session": name,
        "gpu": gpu,
        "key": str(key),
        "binary_gz": str(binary_gz),
        "checkpoint_sha256": ckpt_sha,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    try:
        with tempfile.TemporaryDirectory(prefix="r83-upload-") as tmp_s:
            tmp = Path(tmp_s)
            setup_sh = tmp / "setup.sh"
            setup_sh.write_bytes(REMOTE_SETUP_SCRIPT.encode("utf-8"))
            upload = tmp / "gpu_payload.tar"
            with tarfile.open(upload, "w") as tf:
                tf.add(setup_sh, arcname="setup.sh")
                tf.add(binary_gz, arcname="r83_arch_experiment.gz")
                tf.add(checkpoint, arcname="r83.alife-checkpoint")
            print(f"Uploading binary + ephemeral R83 checkpoint ({upload.stat().st_size / 1e6:.1f} MB)...", flush=True)
            run_ssh(
                name,
                key,
                "set -e; mkdir -p /content/work/alife-tmp; "
                "tar xf - -C /content; "
                "gzip -dc /content/r83_arch_experiment.gz > /content/work/r83_arch_experiment; "
                "mv /content/r83.alife-checkpoint /dev/shm/r83.alife-checkpoint; "
                "rm -f /content/r83_arch_experiment.gz; "
                "sha256sum /dev/shm/r83.alife-checkpoint; "
                "bash /content/setup.sh setup-gpu",
                stdin_path=upload,
                timeout=300,
            )
        info["hardware"] = probe_remote_hardware(name, key)
        info["usage"] = get_colab_usage()
        state_file.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(
            f"Session {name} ready: adapter={info['hardware'].get('adapter_name')} "
            f"nproc={info['hardware'].get('nproc')} mem={info['hardware'].get('mem_gb')}GB "
            f"rate={info['usage'].get('usage_rate_cu_hr')} CU/hr "
            f"balance={info['usage'].get('balance_cu')} CU",
            flush=True,
        )
    except Exception:
        print(f"Setup failed; stopping {name}...", flush=True)
        stop_gpu_session(state_file, raise_on_failure=False)
        raise
    return info


def list_active_colab_sessions(*, timeout: int = 30) -> list[str] | None:
    """Return active Colab session names from `colab sessions`, or None if the query failed."""
    try:
        res = sp.run(["colab", "sessions"], capture_output=True, text=True, check=False, timeout=timeout)
    except Exception:
        return None
    if res.returncode != 0:
        return None
    txt = (res.stdout or "") + "\n" + (res.stderr or "")
    return re.findall(r"^\s*\[([^\]]+)\]", txt, flags=re.MULTILINE)


def stop_gpu_session(
    state_file: Path,
    *,
    retries: int = 2,
    retry_delay_s: float = 3.0,
    raise_on_failure: bool = True,
) -> bool:
    """Stop our tracked Colab session and remove `state_file` ONLY after confirming it is stopped.

    Never drops the session record if `colab stop` fails and the session cannot be confirmed absent.
    Returns True if confirmed stopped (or no state file existed), False if stop could not be verified
    when `raise_on_failure=False`.
    """
    if not state_file.exists():
        print("No active session state file found.", flush=True)
        return True
    info = json.loads(state_file.read_text(encoding="utf-8"))
    name = info["session"]
    last_err = ""

    for attempt in range(max(1, retries)):
        print(
            f"Stopping our Colab session {name} (attempt {attempt + 1}/{max(1, retries)})...",
            flush=True,
        )
        try:
            res = sp.run(
                ["colab", "stop", "-s", name],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            stop_rc = res.returncode
            stop_out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        except Exception as exc:
            stop_rc = -1
            stop_out = str(exc)

        active = list_active_colab_sessions()
        if active is not None and name not in active:
            state_file.unlink(missing_ok=True)
            print(f"Confirmed Colab session {name} is stopped; removed {state_file}.", flush=True)
            return True

        if stop_rc == 0 and active is None:
            # Stop reported exit 0 but `colab sessions` verification failed; do NOT drop blindly.
            last_err = f"colab stop exited 0 but `colab sessions` verification failed (output={stop_out!r})"
        elif active is not None and name in active:
            last_err = f"session {name} is still listed in `colab sessions` (stop_rc={stop_rc}, output={stop_out!r})"
        else:
            last_err = f"colab stop failed (rc={stop_rc}, output={stop_out!r}) and `colab sessions` unavailable"

        print(f"WARNING: stop verification failed for {name}: {last_err}", flush=True)
        if attempt + 1 < max(1, retries) and retry_delay_s > 0:
            time.sleep(retry_delay_s)

    print(
        f"ERROR: Preserving session record {state_file} because stop of {name} could not be verified: {last_err}",
        flush=True,
    )
    if raise_on_failure:
        raise RuntimeError(f"Failed to verify stop of Colab session {name}: {last_err}")
    return False


def sync_remote_stage_outputs(
    session_name: str,
    key_path: Path,
    stage_name: str,
    local_out_dir: Path,
    *,
    include_logs: bool = True,
) -> tuple[int, int]:
    """Download completed JSON files (and optionally logs) from a remote stage atomically.

    Thread-safe across concurrent multi-VM workers. Returns (n_json_extracted, n_json_newly_added).
    """
    local_out_dir.mkdir(parents=True, exist_ok=True)
    tok = f"{os.getpid()}_{threading.get_ident()}_{secrets.token_hex(3)}"
    archive_local = local_out_dir.parent / f"{stage_name}_sync_{tok}.tar.gz"
    paths = f"out/{stage_name}" + (f" logs/{stage_name}" if include_logs else "")
    remote_cmd = (
        f"cd /content/work && "
        f"tar czf - $(for p in {paths}; do [ -e \"$p\" ] && echo \"$p\"; done)"
    )
    receive_gzip(session_name, key_path, remote_cmd, archive_local)
    extracted = 0
    newly_added = 0
    try:
        with tarfile.open(archive_local, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if member.name.startswith(f"out/{stage_name}/") and member.name.endswith(".json"):
                    target = local_out_dir / Path(member.name).name
                    with tf.extractfile(member) as src_f:
                        raw = src_f.read()
                    # Validate JSON parses before atomically writing so partial writes never land!
                    json.loads(raw.decode("utf-8"))
                    with _FS_LOCK:
                        existed = target.exists()
                        _atomic_write_bytes(target, raw)
                    extracted += 1
                    if not existed:
                        newly_added += 1
                elif member.name.startswith(f"logs/{stage_name}/"):
                    log_dir = local_out_dir / "_logs" / stage_name
                    log_dir.mkdir(parents=True, exist_ok=True)
                    target = log_dir / Path(member.name).name
                    with tf.extractfile(member) as src_f:
                        raw = src_f.read()
                    _atomic_write_bytes(target, raw)
    finally:
        archive_local.unlink(missing_ok=True)
    return extracted, newly_added


def job_is_valid_locally(
    job: dict[str, Any],
    local_out_dir: Path,
    *,
    expected_adapter: str | None = None,
    expected_audit_by_id: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    local_file = local_out_dir / Path(job["out_path"]).name
    if not local_file.exists():
        return False, "missing"
    try:
        data = json.loads(local_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"json_error: {exc}"
    return analyze.validate_trial_report(
        data,
        expected_job=job,
        expected_checkpoint_sha256=EXPECTED_R83_SHA256,
        expected_adapter=expected_adapter,
        expected_audit_by_id=expected_audit_by_id,
    )


def _poll_remote_stage_until_done(
    session_name: str,
    key_path: Path,
    stage_name: str,
    local_out_dir: Path,
    expected_total: int,
    *,
    poll_interval: int = 30,
    sync_interval_secs: int = 180,
    max_consecutive_ssh_errors: int = 8,
) -> Path:
    """Monitor an active remote stage with periodic incremental local backups."""
    t0 = time.time()
    last_sync_ts = time.time()
    last_synced_done = -1
    consecutive_errors = 0

    while True:
        time.sleep(poll_interval)
        check_cmd = (
            f"done=$(ls -1 /content/work/out/{stage_name}/*.json 2>/dev/null | wc -l); "
            f"pid=$(cat /content/work/logs/{stage_name}/driver.pid 2>/dev/null || echo 0); "
            f"alive=0; if [ \"$pid\" -gt 0 ] && kill -0 \"$pid\" 2>/dev/null; then alive=1; fi; "
            f"procs=$(pgrep -fc '/content/work/r83_arch_experiment' 2>/dev/null || echo 0); "
            f"rc=$(cat /content/work/logs/{stage_name}/exit_code.txt 2>/dev/null || echo NONE); "
            f"gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits | head -1); "
            f"echo \"STATE alive=$alive procs=$procs rc=$rc done=$done gpu=$gpu\""
        )
        try:
            res = run_ssh(session_name, key_path, check_cmd, capture=True, retries=3, timeout=60)
            out = res.stdout.decode("utf-8", errors="replace").strip()
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            print(
                f"[{stage_name}] poll transient error ({consecutive_errors}/{max_consecutive_ssh_errors}): {exc}",
                flush=True,
            )
            if consecutive_errors >= max_consecutive_ssh_errors:
                raise RuntimeError(
                    f"Colab session {session_name} unreachable after {consecutive_errors} consecutive polls"
                ) from exc
            continue

        state_line = ""
        for line in out.splitlines():
            if line.startswith("STATE "):
                state_line = line
                break
        m_done = re.search(r"done=(\d+)", state_line)
        done_now = int(m_done.group(1)) if m_done else 0
        print(
            f"[{stage_name}] t={time.time() - t0:.0f}s {state_line} (target={expected_total})",
            flush=True,
        )

        # Incremental backup whenever new completed JSONs exist and sync interval elapsed!
        now = time.time()
        if done_now > last_synced_done and done_now > 0 and (
            (now - last_sync_ts) >= sync_interval_secs or (done_now - max(last_synced_done, 0)) >= 12
        ):
            try:
                ext, added = sync_remote_stage_outputs(
                    session_name, key_path, stage_name, local_out_dir, include_logs=True
                )
                last_synced_done = done_now
                last_sync_ts = now
                print(
                    f"[{stage_name}] incremental backup synced {ext} files (+{added} new) -> {local_out_dir}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[{stage_name}] incremental backup warning: {exc}", flush=True)

        if "rc=0 " in state_line:
            break
        if "rc=" in state_line and "rc=NONE" not in state_line:
            # Always salvage completed JSONs before raising!
            try:
                sync_remote_stage_outputs(session_name, key_path, stage_name, local_out_dir, include_logs=True)
            except Exception:
                pass
            tail_res = run_ssh(
                session_name,
                key_path,
                f"for f in /content/work/logs/{stage_name}/*.stderr.log /content/work/logs/{stage_name}/driver.log; do "
                f"[ -f \"$f\" ] && echo \"--- $f ---\" && tail -n 15 \"$f\"; done",
                capture=True,
                retries=2,
                timeout=60,
            )
            print(tail_res.stdout.decode("utf-8", errors="replace"), flush=True)
            raise RuntimeError(f"Remote stage {stage_name} failed: {state_line}")
        if "alive=0 " in state_line and "rc=NONE" in state_line:
            time.sleep(3)
            tail_res = run_ssh(
                session_name,
                key_path,
                f"cat /content/work/logs/{stage_name}/exit_code.txt 2>/dev/null || echo STILL_NONE; "
                f"for f in /content/work/logs/{stage_name}/*.stderr.log /content/work/logs/{stage_name}/driver.log; do "
                f"[ -f \"$f\" ] && echo \"--- $f ---\" && tail -n 15 \"$f\"; done",
                capture=True,
                retries=2,
                timeout=60,
            )
            txt = tail_res.stdout.decode("utf-8", errors="replace")
            if txt.splitlines() and txt.splitlines()[0].strip() == "0":
                break
            try:
                sync_remote_stage_outputs(session_name, key_path, stage_name, local_out_dir, include_logs=True)
            except Exception:
                pass
            print(txt, flush=True)
            raise RuntimeError(f"Remote stage {stage_name} exited unexpectedly: {state_line}")

    ext, added = sync_remote_stage_outputs(session_name, key_path, stage_name, local_out_dir, include_logs=True)
    print(f"[{stage_name}] Final sync complete: {ext} files (+{added} new) -> {local_out_dir}", flush=True)
    return local_out_dir


def attach_remote_stage(
    state_file: Path,
    stage_name: str,
    local_out_dir: Path,
    expected_total: int,
    *,
    poll_interval: int = 30,
    sync_interval_secs: int = 180,
) -> Path:
    """Attach to an ALREADY-RUNNING remote stage without relaunching it."""
    info = json.loads(state_file.read_text(encoding="utf-8"))
    name = info["session"]
    key = Path(info["key"])
    # Immediately snapshot whatever is already finished on the VM before polling.
    try:
        ext, added = sync_remote_stage_outputs(name, key, stage_name, local_out_dir, include_logs=True)
        print(f"[{stage_name}] Initial attach sync: {ext} files (+{added} new) -> {local_out_dir}", flush=True)
    except Exception as exc:
        print(f"[{stage_name}] Initial attach sync note: {exc}", flush=True)

    # Check if already finished!
    check = run_ssh(
        name,
        key,
        f"rc=$(cat /content/work/logs/{stage_name}/exit_code.txt 2>/dev/null || echo NONE); echo RC=$rc",
        capture=True,
        retries=3,
        timeout=60,
    ).stdout.decode("utf-8", errors="replace")
    if "RC=0" in check:
        ext, added = sync_remote_stage_outputs(name, key, stage_name, local_out_dir, include_logs=True)
        print(f"[{stage_name}] Stage was already finished; synced {ext} files (+{added} new).", flush=True)
        return local_out_dir

    return _poll_remote_stage_until_done(
        name,
        key,
        stage_name,
        local_out_dir,
        expected_total,
        poll_interval=poll_interval,
        sync_interval_secs=sync_interval_secs,
    )


def run_remote_stage(
    state_file: Path,
    stage_name: str,
    jobs: list[dict[str, Any]],
    workers: int,
    local_out_dir: Path,
    poll_gpu_secs: int = 10,
    sync_interval_secs: int = 180,
    expected_adapter: str | None = None,
) -> Path:
    info = json.loads(state_file.read_text(encoding="utf-8"))
    name = info["session"]
    key = Path(info["key"])
    local_out_dir.mkdir(parents=True, exist_ok=True)

    # Strictly filter out only jobs already present locally AND passing full identity+termination validation!
    pending_jobs = []
    for job in jobs:
        ok, _ = job_is_valid_locally(job, local_out_dir, expected_adapter=expected_adapter)
        if not ok:
            pending_jobs.append(job)

    if not pending_jobs:
        print(f"[{stage_name}] All {len(jobs)} jobs already validly completed locally!", flush=True)
        return local_out_dir

    # Guard against clobbering an already-active remote stage of the same name!
    guard = run_ssh(
        name,
        key,
        f"pid=$(cat /content/work/logs/{stage_name}/driver.pid 2>/dev/null || echo 0); "
        f"if [ \"$pid\" -gt 0 ] && kill -0 \"$pid\" 2>/dev/null; then echo ACTIVE_PID=$pid; else echo IDLE; fi",
        capture=True,
        retries=3,
        timeout=60,
    ).stdout.decode("utf-8", errors="replace")
    if "ACTIVE_PID=" in guard:
        print(f"[{stage_name}] Remote stage already active ({guard.strip()}); attaching instead of relaunching!", flush=True)
        return _poll_remote_stage_until_done(
            name,
            key,
            stage_name,
            local_out_dir,
            len(pending_jobs),
            sync_interval_secs=sync_interval_secs,
        )

    print(
        f"[{stage_name}] Dispatching {len(pending_jobs)}/{len(jobs)} jobs across {workers} GPU workers on {name}...",
        flush=True,
    )

    shards: list[list[dict[str, Any]]] = [[] for _ in range(max(1, min(workers, len(pending_jobs))))]
    for i, job in enumerate(pending_jobs):
        remote_job = dict(job)
        remote_job["out_path"] = f"/content/work/out/{stage_name}/{Path(job['out_path']).name}"
        shards[i % len(shards)].append(remote_job)

    remote_script = f"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/work/jobs/{stage_name} /content/work/out/{stage_name} /content/work/logs/{stage_name} /content/work/alife-tmp

if [ -f /content/work/vulkan_env.sh ]; then
    source /content/work/vulkan_env.sh
else
    export LD_LIBRARY_PATH="/usr/lib64-nvidia"
    export VK_DRIVER_FILES=/tmp/nvidia_real_icd.json
    export VK_ICD_FILENAMES=/tmp/nvidia_real_icd.json
fi
export WGPU_BACKEND=vulkan
export ALIFE_GPU_BACKEND=vulkan
export ALIFE_NO_AUDIO=1
export ALIFE_SLM_PRIOR=off
export ALIFE_SLM_PRIOR_BACKEND=off
export ALIFE_WORKBENCH_DISABLE_SLM=1
# Parallel lineage archives can exhaust the RAM disk. Only the shared
# read-only donor belongs there. Trial scratch uses the VM's local disk.
export TMPDIR=/content/work/alife-tmp
export RUST_MIN_STACK=33554432

MON_LOG=/content/work/logs/{stage_name}/gpu_monitor.csv
echo "ts,gpu_util,mem_used_mb,mem_total_mb,power_w,temp_c" > "$MON_LOG"
(
    while true; do
        ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        line=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits | head -1)
        echo "$ts,$line" >> "$MON_LOG"
        sleep {poll_gpu_secs}
    done
) &
MON_PID=$!
trap 'kill $MON_PID 2>/dev/null || true' EXIT

PIDS=()
for shard in /content/work/jobs/{stage_name}/shard_*.json; do
    base=$(basename "$shard" .json)
    /content/work/r83_arch_experiment run-batch \\
        --checkpoint /dev/shm/r83.alife-checkpoint \\
        --jobs "$shard" --resume \\
        > /content/work/logs/{stage_name}/$base.stdout.log \\
        2> /content/work/logs/{stage_name}/$base.stderr.log &
    PIDS+=($!)
done

FAIL=0
for pid in "${{PIDS[@]}}"; do
    if ! wait "$pid"; then
        FAIL=1
    fi
done
kill $MON_PID 2>/dev/null || true
echo "$FAIL" > /content/work/logs/{stage_name}/exit_code.txt
exit $FAIL
"""

    with tempfile.TemporaryDirectory(prefix=f"r83-{stage_name}-") as tmp_s:
        tmp = Path(tmp_s)
        upload = tmp / "stage_jobs.tar"
        runner_local = tmp / "run_stage.sh"
        runner_local.write_bytes(remote_script.encode("utf-8"))
        with tarfile.open(upload, "w") as tf:
            tf.add(runner_local, arcname="run_stage.sh")
            for w_idx, shard in enumerate(shards):
                shard_file = tmp / f"shard_{w_idx}.json"
                shard_file.write_text(json.dumps(shard, indent=2) + "\n", encoding="utf-8")
                tf.add(shard_file, arcname=f"shard_{w_idx}.json")

        launch_cmd = (
            f"set -euo pipefail; "
            f"mkdir -p /content/work/jobs/{stage_name} /content/work/out/{stage_name} /content/work/logs/{stage_name} /content/work/alife-tmp; "
            f"rm -f /content/work/jobs/{stage_name}/shard_*.json /content/work/logs/{stage_name}/exit_code.txt; "
            f"tar xf - -C /content/work/jobs/{stage_name}; "
            f"chmod +x /content/work/jobs/{stage_name}/run_stage.sh; "
            f"nohup bash /content/work/jobs/{stage_name}/run_stage.sh "
            f">/content/work/logs/{stage_name}/driver.log 2>&1 </dev/null & "
            f"echo $! > /content/work/logs/{stage_name}/driver.pid; "
            f"echo LAUNCHED_PID=$(cat /content/work/logs/{stage_name}/driver.pid)"
        )
        run_ssh(name, key, launch_cmd, stdin_path=upload, retries=4, timeout=120)

    return _poll_remote_stage_until_done(
        name,
        key,
        stage_name,
        local_out_dir,
        len(pending_jobs),
        sync_interval_secs=sync_interval_secs,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--force", action="store_true")

    s = sub.add_parser("start-gpu")
    s.add_argument("--gpu", choices=["T4", "L4", "G4", "A100", "H100"], default="L4")
    s.add_argument("--high-mem", action="store_true")
    s.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    s.add_argument("--state", type=Path, default=DEFAULT_EXP_DIR / "active_session.json")
    s.add_argument("--binary-gz", type=Path, default=None)

    st = sub.add_parser("stop-gpu")
    st.add_argument("--state", type=Path, default=DEFAULT_EXP_DIR / "active_session.json")

    pr = sub.add_parser("probe")
    pr.add_argument("--state", type=Path, default=DEFAULT_EXP_DIR / "active_session.json")

    args = p.parse_args()
    if args.cmd == "build":
        build_linux_binary(force=args.force)
    elif args.cmd == "start-gpu":
        binary_gz = args.binary_gz if args.binary_gz is not None else build_linux_binary()
        start_gpu_session(args.gpu, binary_gz, args.checkpoint, args.state, high_mem=args.high_mem)
    elif args.cmd == "stop-gpu":
        stop_gpu_session(args.state)
    elif args.cmd == "probe":
        alive, info = check_session_alive(args.state)
        print(json.dumps({"alive": alive, "info": info}, indent=2))


if __name__ == "__main__":
    main()

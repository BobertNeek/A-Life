"""Launch the finite R83 Colab experiment pipeline as a durable hidden local process
with redirected logs and PID/command metadata (no scheduled tasks).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
CREATE_NO_WINDOW = 0x08000000

ROOT = Path(__file__).resolve().parents[3]
RUNNER_SCRIPT = Path(__file__).resolve().parent / "run_experiment.py"
DEFAULT_LAB_DIR = Path(r"D:\Qualia-Local-Lab-20261128\runs\R83-arch-experiment-20261222")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_LAB_DIR)
    p.add_argument("pipeline_args", nargs=argparse.REMAINDER)
    args = p.parse_args()

    extra = list(args.pipeline_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    run_dir = args.out_dir / "_runner"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "pipeline.log"
    pid_path = run_dir / "pipeline.pid"
    cmd_path = run_dir / "pipeline_cmd.json"

    # Refuse duplicate launch if an existing pipeline PID is still alive!
    if pid_path.exists():
        try:
            old_pid = int(pid_path.read_text(encoding="ascii").strip())
            chk = subprocess.run(
                ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {old_pid} -ErrorAction SilentlyContinue).Id"],
                capture_output=True,
                text=True,
            )
            if chk.stdout.strip() == str(old_pid):
                print(f"Pipeline already running (PID {old_pid}); refusing duplicate launch.", flush=True)
                sys.exit(0)
        except Exception:
            pass

    cmd = [sys.executable, "-B", "-u", str(RUNNER_SCRIPT), "--out-dir", str(args.out_dir), "pipeline", *extra]
    log_file = log_path.open("ab")
    log_file.write(f"\n=== LAUNCHED {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n".encode("utf-8"))
    log_file.flush()

    proc = None
    used_mode = ""
    if os.name == "nt":
        for mode, flags in [
            ("breakaway+detached+nowin", CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW),
            ("detached+nowin", DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW),
        ]:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                    close_fds=True,
                )
                used_mode = mode
                break
            except OSError as exc:
                print(f"Spawn mode {mode} failed ({exc}); trying fallback...", flush=True)
    else:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        used_mode = "posix_setsid"

    log_file.close()
    assert proc is not None
    pid_path.write_text(f"{proc.pid}\n", encoding="ascii")
    cmd_path.write_text(
        json.dumps(
            {
                "pid": proc.pid,
                "mode": used_mode,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "cmd": cmd,
                "log_path": str(log_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    time.sleep(2)
    alive = proc.poll() is None
    print(f"LAUNCHED pid={proc.pid} mode={used_mode} alive={alive} log={log_path}", flush=True)


if __name__ == "__main__":
    main()

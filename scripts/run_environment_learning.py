"""Paired Standard2048 Shaper trials. Uses a prebuilt ignored game_app test only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

TEST = "gpu_live_runtime::environment_learning::run_environment_learning"
HERE = Path(__file__).resolve()
MODES = ("learn", "retained", "reversed", "moved", "layout", "appearance", "hearth")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def ridge_plan(panel):
    """The same weather, genes and hand path, with either side heated."""
    specs = []
    for i, seed in enumerate([21419, 53047]):
        for side in (-1, 1):
            for arm in ("independent", "guided", "social"):
                for focus in (0, 1):
                    exposures = ["early", "first", "delayed"]
                    if (side == 1) ^ bool(i) ^ bool(focus):
                        exposures.reverse()
                    for exposure in exposures:
                        specs.append(dict(seed=seed, side=side, arm=arm, exposure=exposure,
                                          focus=focus, ridge=True, lesson=320,
                                          release=480 if arm == "social" else 216,
                                          probe=128, sleep_limit=1024))
    return dict(schema=2, panel=panel, specs=specs,
                modes=["learn", "retained", "reversed", "heat_swap", "extinguished"])


def plan(panel):
    if panel == "ridge":
        return ridge_plan(panel)
    check(panel in ("diagnostic", "full"), "unknown workload")
    small = panel == "diagnostic"
    specs = []
    for i, seed in enumerate([21419] if small else [21419, 53047]):
        for side in (-1, 1):
            for arm in (["independent", "guided"] if small else ["independent", "guided", "social"]):
                exposures = ["early", "first"] if small else ["early", "first", "delayed"]
                if (side == 1) ^ bool(i):
                    exposures.reverse()
                for exposure in exposures:
                    specs.append(dict(seed=seed, side=side, arm=arm, exposure=exposure,
                                      focus=i if arm != "independent" else 0,
                                      lesson=64 if small else 120,
                                      release=224 if arm == "social" else 96,
                                      probe=64 if small else 128, sleep_limit=1024))
    return dict(schema=1, panel=panel, specs=specs, modes=list(MODES[:3] if small else MODES))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


def running(stop):
    try:
        stop.stat()
    except FileNotFoundError:
        return
    raise ValueError(f"STOP-LAB present at {stop}")


def launch(exe, protocol, out, life, mode):
    stop = Path(protocol["stop"])
    running(stop)
    check(digest(exe) == protocol["binary"], "test executable changed")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("ALIFE_", "QUALIA_"))}
    pinned = dict(ALIFE_GPU_BACKEND="vulkan", ALIFE_AUDIO="off", ALIFE_NO_AUDIO="1",
                  ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off",
                  QUALIA_ENV_OUT=str(out), QUALIA_ENV_LIFE=str(life), QUALIA_ENV_STOP=str(stop),
                  QUALIA_ENV_MODE=mode, RUST_MIN_STACK="16777216", RUST_BACKTRACE="1")
    command = [str(exe), "--ignored", "--exact", TEST, "--nocapture", "--test-threads=1"]
    log = out / f"{mode}.log"
    native = out / f"{mode}.jsonl"
    write(out / f"{mode}-launch.json", dict(env=pinned, command=command, started=time.time_ns()))
    with log.open("xb") as stream:
        proc = subprocess.Popen(command, env=env | pinned, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        code = proc.wait()
    success = code == 0 and "1 passed; 0 failed" in log.read_text(errors="replace") and native.is_file()
    write(out / f"{mode}-exit.json", dict(pid=proc.pid, code=code, finished=time.time_ns(),
                                          log=digest(log), trace=digest(native) if native.exists() else None))
    check(success, f"native test failed, partial run preserved in {out}")
    running(stop)


def run(exe, root, stop, panel):
    check(exe.is_file(), "provide prebuilt alife_game_app test executable")
    check(stop.is_absolute() and stop.parent.is_dir(), "provide absolute STOP-LAB path with existing parent")
    running(stop)
    design = plan(panel)
    protocol = dict(design=design, binary=digest(exe), stop=str(stop), driver=digest(HERE),
                    analyzer=digest(HERE.with_name("analyze_environment_learning.py")))
    root.mkdir(parents=True)
    write(root / "protocol.json", protocol)
    for i, spec in enumerate(design["specs"]):
        running(stop)
        out = root / f"{i:03}"
        life = out / "life"
        life.mkdir(parents=True)
        write(out / "spec.json", spec)
        print(i, spec, flush=True)
        launch(exe, protocol, out, life, "learn")
        if not (life / "boundary.json").exists():
            # An occupied site or incomplete sleep is an observed outcome.
            continue
        initial = inventory(life)
        write(out / "inventory.json", initial)
        for mode in design["modes"][1:]:
            running(stop)
            # Never let a probe's automatic publication change another probe.
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                copy = shutil.copytree(life, Path(tmp) / "copy")
                check(inventory(copy) == initial, "inexact branch")
                launch(exe, protocol, out, copy, mode)
        check(inventory(life) == initial, "source changed")
    from analyze_environment_learning import audit
    report = audit(root)
    write(root / "report.json", report)
    print(json.dumps(report["counts"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["diagnostic", "full", "ridge"], required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop", type=Path, required=True)
    args = parser.parse_args()
    run(args.exe.resolve(), args.out.resolve(), args.stop, args.panel)

"""Append-only recovery of the detached Island screen journal.

An evaluator exit code alone cannot prove a foreground stop. The host guard's
exit-75 receipt identifies the interrupted runner, its inputs and time window.
The first screen invocation predates per-attempt interruption records.
"""

import hashlib
import json
import math
from pathlib import Path
import re
import stat

from care_host import sha256
from sensor_feeding_replay import require


def journal_json(text):
    def unique(pairs):
        data = dict(pairs)
        require(len(data) == len(pairs), "duplicate journal field")
        return data

    def invalid(number):
        raise ValueError(f"non-finite journal value: {number}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def read_journal(path):
    return journal_json(path.read_text(encoding="utf-8"))


def regular(path, directory):
    info = path.lstat()
    if directory is None:
        directory = stat.S_ISDIR(info.st_mode)
    kind = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    require(kind and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
            f"unexpected path type, link or alias: {path}")
    return directory


def plain_path(path, *, directory=True):
    """Reject aliases before resolving anything that could redirect a write."""
    require(".." not in path.parts, f"parent traversal in {path}")
    path = path.absolute()
    for parent in reversed(path.parents):
        regular(parent, True)
    regular(path, directory)
    require(path.resolve(strict=True) == path, f"noncanonical path: {path}")
    return path


def check_archive(root):
    """Check for links before any replay reader opens a nested archive input."""
    pending = [plain_path(root)]
    while pending:
        for path in pending.pop().iterdir():
            if regular(path, None):
                pending.append(path)


def inventory(root, evaluator):
    """Only the known single-level output layout may be extended."""
    plain_path(root)
    allowed = {"training-source.json", "executables.json", "screen-inputs.json", "results.json"}
    paths = set()
    for entry in root.iterdir():
        if entry.name in allowed:
            regular(entry, False)
            continue
        require(entry.name in ("logs", "bin", "island", "interruptions"), f"unrelated entry: {entry}")
        regular(entry, True)
        for file in entry.iterdir():
            regular(file, False)
            if entry.name == "bin":
                require(file.name == evaluator + ".exe", "unexpected screen binary")
            else:
                paths.add(file)
    return paths


def guard_window(raw, archive, output, source, previous):
    """Validate the external lab guard command, never an evaluator's own exit."""
    receipt = journal_json(raw)
    begin, end = receipt["begin_ns"], receipt["end_ns"]
    require(all(type(receipt[key]) is int for key in ("pending_ns", "begin_ns", "end_ns", "exit_code", "pid"))
            and receipt["exit_code"] == 75 and receipt["pid"] > 0
            and 0 < receipt["pending_ns"] <= begin < end
            and abs((end - begin) / 1e9 - receipt["elapsed_seconds"]) < 1,
            "not a completed foreground interruption")
    cmd = receipt["cmd"]
    require(isinstance(cmd, list) and len(cmd) >= 10 and all(isinstance(s, str) for s in cmd)
            and "-B" in cmd[:3], "invalid guard command")
    i = cmd.index("-B") + 1
    cwd = Path(receipt["directory"])
    require(Path(cmd[0]).stem.lower() in ("python", "python3", "py") and cmd[1:i] in (["-B"], ["-3.14", "-B"])
            and cwd.is_absolute() and cwd / cmd[i] == cwd / "scripts" / "run_sensor_feeding_pair.py"
            and cmd[i + 1] == ("resume" if previous else "screen"), "guard did not stop this screen runner")
    args = cmd[i + 2:]
    flags = dict(zip(args[::2], args[1::2]))
    expected = {"--frozen": str(archive), "--output": str(output), "--source": str(source or flags.get("--source"))}
    if previous:
        expected["--interruption"] = previous
    require(len(args) == 2 * len(expected) and flags == expected and Path(flags["--source"]).is_absolute(),
            "guard command refers to another study or attempt")
    return begin, end, Path(flags["--source"])


def unfinished(path, prefix):
    """A recognizable truncated write can be preserved. A complete payload cannot be rerolled."""
    if not path.stat().st_size:
        return
    data = path.read_text("utf-8")
    try:
        json.loads(data)
    except json.JSONDecodeError as error:
        tail = data[error.pos:].strip()
        truncated = (error.msg.startswith("Unterminated string") or not tail
                     or tail in ("t", "tr", "tru", "f", "fa", "fal", "fals", "n", "nu", "nul", ".", "-")
                     or re.fullmatch(r"[eE][+-]?", tail))
        require(truncated and (prefix.startswith(data) or data.startswith(prefix)),
                f"malformed partial write: {path}")
        return
    raise ValueError(f"unverified complete output at {path}")


def interrupted_files(files, log, command, binary_pin, env):
    out, err = log.with_suffix(".out"), log.with_suffix(".err")
    require(err not in files or err.stat().st_size == 0, "evaluator diagnostics require investigation")
    for path in files - {log, err}:
        unfinished(path, '{\n  "schema": "alife.generational_survivor_graduation.v1",\n  "schema_version": 1,')
    if log not in files:
        return
    try:
        entry = read_journal(log)
    except json.JSONDecodeError:
        # Trial writes the command, pin and environment before timing/exit.
        text = log.read_text("utf-8")
        prefix = json.dumps(dict(command=command, sha256=binary_pin, env=env), indent=2)[:-2] + ',\n  "seconds": '
        require(not re.search(r'"exit"\s*:\s*0', text),
                "unrecognized or successful partial command")
        unfinished(log, prefix)
        return
    empty = hashlib.sha256(b"").hexdigest()
    require(set(entry) == {"command", "sha256", "env", "exit", "seconds", "stdout", "stderr"}
            and entry["command"] == command and entry["sha256"] == binary_pin and entry["env"] == env
            and type(entry["exit"]) is int and entry["exit"] != 0
            and type(entry["seconds"]) in (float, int) and math.isfinite(entry["seconds"])
            and entry["seconds"] >= 0 and entry["stdout"] == (sha256(out) if out in files else empty)
            and entry["stderr"] == empty, "failed evaluator command identity or log changed")


class ScreenRecovery:
    """Read a contiguous verified prefix. Switch to writing only at a proven stop."""

    def __init__(self, root, archive, evaluator, env, *, source=None, interruption=None):
        self.root, self.archive, self.program, self.env = root, archive, evaluator, env
        self.source = source
        self.interruption = interruption
        self.resume = source is not None
        self.remaining = inventory(root, evaluator)
        self.previous_guard = None
        self.last_end = 0
        self.history = {}
        self.old_logs = set()
        self.anchor = root / "screen-inputs.json"

    def _event(self, trial, label, files, log, command, path, raw):
        begin, end, self.source = guard_window(raw, self.archive, self.root, self.source, self.previous_guard)
        require(begin > self.last_end and all(begin <= p.stat().st_mtime_ns <= end for p in files or {self.anchor}),
                "interruption does not cover this attempt")
        interrupted_files(files, log, command, trial.pins[self.program], self.env)
        self.last_end, self.previous_guard = end, path
        return dict(schema=1, attempt=label, receipt_path=path, receipt=raw,
                    prefix_sha256=hashlib.sha256(json.dumps(trial.files, sort_keys=True).encode()).hexdigest(),
                    artifacts={p.relative_to(self.root).as_posix(): sha256(p) for p in files})

    def select(self, trial, job, arguments):
        """Return the verified successful label or a fresh retry name. None means preflight only."""
        attempt = 1
        while True:
            label = job if attempt == 1 else f"{job}-attempt-{attempt:02d}"
            output = self.root / "island" / f"{label}.json"
            log = self.root / "logs" / f"{label}.json"
            marker = self.root / "interruptions" / f"{label}.json"
            expected = {log, log.with_suffix(".out"), log.with_suffix(".err"), output}
            files = expected & self.remaining
            self.remaining -= files
            if marker not in self.remaining and log in files:
                try:
                    entry = read_journal(log)
                except json.JSONDecodeError:
                    entry = None
                if entry is not None and entry["exit"] == 0:
                    require(files == expected, f"missing files for successful command {label}")
                    self.anchor = log
                    return label  # The normal caller verifies every hash, identity and score.
            command = [str(self.root / "bin" / f"{self.program}.exe"), *map(str, arguments(output))]
            if marker in self.remaining:
                self.remaining.remove(marker)
                saved = read_journal(marker)
                event = self._event(trial, label, files, log, command, saved["receipt_path"], saved["receipt"])
            else:
                require(self.interruption and not self.remaining and not (self.root / "results.json").exists(),
                        f"incomplete or out-of-order screen journal at {label}")
                receipt = plain_path(self.interruption, directory=False)
                event = self._event(trial, label, files, log, command, str(receipt), receipt.read_bytes().decode("utf-8"))
                if not self.resume:
                    print(f"Verified {len(trial.commands)} completed screens and foreground interruption at {label}. "
                          "No evaluator launched.")
                    return None
                trial.live = True
                trial.source = self.source
            trial.record(marker, event)
            self.anchor = marker
            self.history[label] = sha256(marker)
            self.old_logs.update(p.name for p in files if p.parent == log.parent)
            attempt += 1
            if trial.live:
                return f"{job}-attempt-{attempt:02d}"

    def finish(self, trial, summary):
        require(not self.remaining, "unexpected detached screen files")
        if self.history:
            summary["interruptions"] = self.history
            summary["screen_commands"] = {label: trial.files[f"logs/{label}.json"] for label in sorted(trial.commands)}
        if self.resume and not trial.live and not (self.root / "results.json").exists():
            # No evaluator work remains. All eight command journals and reports
            # have independently passed, so only publish the missing summary.
            receipt = plain_path(self.interruption, directory=False)
            begin, end, _ = guard_window(receipt.read_bytes().decode("utf-8"), self.archive,
                                         self.root, self.source, self.previous_guard)
            require(begin > self.last_end and begin <= self.anchor.stat().st_mtime_ns <= end,
                    "guard did not interrupt summary publication")
            trial.live = True

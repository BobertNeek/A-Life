"""Guarded publication of a fixed sequence of breed comparison observations.

The evaluator owns the order and the meaning of each result. This journal
only seals files, checks a stopped invocation and publishes the next unit.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

from run_world_epoch import digest, unique_object


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def plain(path, directory):
    info = path.lstat()
    kind = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    require(kind and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            f"Unexpected comparison path or alias: {path}")


def inventory(root, start=None):
    """Include empty directories and all suite files. Never follow output aliases."""
    files = {}
    pending = [start or root]
    while pending:
        path = pending.pop()
        key = path.relative_to(root).as_posix()
        if key in ("progress.json", "progress.lock"):
            plain(path, False)
            continue
        directory = path == root or stat.S_ISDIR(path.lstat().st_mode)
        plain(path, directory)
        if path != root:
            files[key] = None if directory else digest(path)
        if directory:
            pending.extend(path.iterdir())
    return files


def invocation():
    return dict(directory=str(Path.cwd()), script=str(Path(sys.argv[0]).absolute()), args=sys.argv[1:],
                pid=os.getpid(), parent_pid=os.getppid(), started_ns=time.time_ns())


def guard_stop(path, launch, last_write):
    """Require the host's receipt for this exact Python invocation, never a child's exit."""
    plain(path, False)
    raw = path.read_bytes().decode("utf-8")
    receipt = json.loads(raw, object_pairs_hook=unique_object)
    integers = ("pending_ns", "begin_ns", "end_ns", "pid", "exit_code")
    require(isinstance(receipt, dict) and all(type(receipt.get(k)) is int for k in integers), "Invalid guard receipt")
    begin, end, elapsed = receipt["begin_ns"], receipt["end_ns"], receipt.get("elapsed_seconds")
    require(receipt["exit_code"] == 75 and receipt["pid"] > 0
            and 0 < receipt["pending_ns"] <= begin <= launch["started_ns"] <= last_write <= end <= time.time_ns()
            and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0
            and abs(elapsed - (end - begin) / 1e9) < 1,
            "Expected an exit-75 foreground guard receipt covering this attempt")
    cmd = receipt.get("cmd")
    require(isinstance(cmd, list) and all(isinstance(x, str) for x in cmd)
            and len(cmd) >= 3 and isinstance(receipt.get("directory"), str)
            and Path(receipt["directory"]) == Path(launch["directory"]),
            "Wrong guard command or directory")
    launcher = Path(cmd[0]).stem.lower()
    start = 2 if launcher == "py" and cmd[1] == "-3.14" else 1
    require(launcher in ("py", "python", "python3", "python3.14")
            and receipt["pid"] in (launch["pid"], launch["parent_pid"])
            and cmd[start:start + 1] == ["-B"] and len(cmd) > start + 1
            and Path(launch["directory"]) / cmd[start + 1] == Path(launch["script"])
            and cmd[start + 2:] == launch["args"], "Guard did not interrupt this comparison command")
    return raw, end


@contextmanager
def exclusive(root, resume):
    """Use a separate byte so Windows readers can still verify all input pins."""
    path = root / "progress.lock"
    if not resume:
        with path.open("xb") as stream:
            stream.write(b"1")
    plain(path, False)
    with path.open("r+b") as stream:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(stream.read() == b"1", "Invalid comparison lock")
        yield


class Journal:
    """Exactly one writer, one in-flight observation and a contiguous sealed prefix."""

    def __init__(self, root, guard):
        self.root = root
        self.path = root / "progress.json"
        self.index = 0
        self.live = False
        self.inputs = None
        self.previous = None
        if guard is None:
            return
        plain(self.path, False)
        self.previous = self.path.read_bytes()
        doc = json.loads(self.previous, object_pairs_hook=unique_object)
        state = self.state = doc["state"]
        require(self.previous == encoded(dict(state=state, sha256=fingerprint(state)))
                and state["schema"] == "qualia.breed.progress.v1", "Changed comparison journal")
        require(state["status"] == "running", "Failed or finished comparison cannot be resumed")
        self.stop, end = guard_stop(guard, state["launch"], self.path.stat().st_mtime_ns)
        self.guard_path = str(guard.absolute())
        files = inventory(root)
        active = state["active"]
        self.partial = {}
        if active:
            pending = self.pending(active["kind"])
            self.partial = {k: v for k, v in files.items() if k == pending.name or k.startswith(pending.name + "/")}
            if "ready" in active:
                self.verify_ready(files, active)
            else:
                require(files == state["files"] | self.partial, "Changed or out-of-order comparison evidence")
                require(active["observed"].items() <= self.partial.items(), "Edited or missing partial observations")
                if self.partial:
                    require(all(state["launch"]["started_ns"] <= (root / k).stat().st_mtime_ns <= end
                                for k in self.partial), "Partial observation outside the interruption window")
                    plain(pending, active["kind"] == "rooms")
                    if active["kind"] == "rooms":
                        require(not (pending / "rooms.json").exists() and not (pending / "island.json").exists(),
                                "Unsealed complete panel cannot be retried")
                    elif active["kind"] == "island":
                        # Island prints only its final report. Never reroll a
                        # complete or ambiguous native result without an exit.
                        require(pending.stat().st_size == 0, "Unsealed Island output cannot be retried")
        else:
            require(files == state["files"], "Changed or out-of-order comparison evidence")
        self.inputs = json.loads((root / "inputs.json").read_bytes(), object_pairs_hook=unique_object)

    def checkpoint(self):
        if self.previous is not None:
            plain(self.path, False)
            require(self.path.read_bytes() == self.previous, "Comparison journal edited during execution")
        else:
            require(not os.path.lexists(self.path), "Comparison journal already exists")
        pending = self.root / "progress.pending"
        data = encoded(dict(state=self.state, sha256=fingerprint(self.state)))
        with pending.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, self.path)
        self.previous = data

    def prepare(self, inputs):
        if self.inputs is not None:
            require(encoded(inputs) == encoded(self.inputs), "Comparison inputs or protocol changed")
            return
        files = inventory(self.root)
        require(set(files) == {"inputs.json"}, "Expected a fresh comparison directory")
        self.state = dict(schema="qualia.breed.progress.v1", status="running", launch=invocation(),
                          completed=[], active=None, interruptions=[], files=files, panel=None)
        self.checkpoint()
        self.live = True

    def pending(self, kind):
        require(kind in ("rooms", "island", "summary", "report"), "Invalid comparison stage")
        return self.root / f"attempt-{len(self.state['interruptions']) + 1:04d}.{kind}.partial"

    def observe(self, path):
        """Preserve partial suite evidence, even though only a whole clean panel can be reused."""
        plain(path, False)
        self.state["active"]["observed"][path.relative_to(self.root).as_posix()] = digest(path)
        self.checkpoint()

    def pin_panel(self, current):
        require(self.live and self.state["panel"] is None, "Unexpected first panel")
        self.state["panel"] = current
        self.checkpoint()

    def published(self, active):
        target = Path(active["target"])
        pending = self.pending(active["kind"]).name
        files = self.state["files"].copy()
        for directory in target.parents:
            if directory != Path("."):
                files[directory.as_posix()] = None
        for key, value in active["ready"].items():
            files[(target / Path(key).relative_to(pending)).as_posix()] = value
        return files

    def verify_ready(self, files, active):
        final = self.published(active)
        # An interruption can fall between making the final parent
        # directories and atomically renaming the verified payload.
        if files != final:
            staged = self.state["files"] | active["ready"]
            for directory in Path(active["target"]).parents:
                key = directory.as_posix()
                if key in files:
                    staged[key] = None
            require(files == staged, "Changed staged comparison evidence")
        return final

    def publish(self, target):
        # The caller checkpoints this change together with the guard receipt
        # on recovery. Never pair a new journal timestamp with the old launch.
        active = self.state["active"]
        final = self.verify_ready(inventory(self.root), active)
        pending = self.pending(active["kind"])
        if pending.exists():
            require(not os.path.lexists(target), "Observation already exists")
            target.parent.mkdir(parents=True, exist_ok=True)
            pending.rename(target)
        self.state["files"] = final
        self.state["completed"].append(active["target"])
        self.state["active"] = None
        if active["kind"] == "report":
            self.state["status"] = "finished"

    def resume(self, kind, target, key):
        active = self.state["active"]
        if active:
            require((active["target"], active["kind"]) == (key, kind), "Wrong interrupted stage")
        ready = bool(active and "ready" in active)
        if ready:
            self.publish(target)  # All checks passed before the guard stopped publication.
        else:
            self.state["files"].update(self.partial)  # Freeze in place. A new attempt gets a different name.
        self.state["interruptions"].append(dict(launch=self.state["launch"], guard=self.stop, path=self.guard_path,
                                                 stage=key, ready=ready, partial=[] if ready else sorted(self.partial)))
        self.state.update(active=None, launch=invocation())
        self.checkpoint()
        self.live = True
        return ready

    @contextmanager
    def stage(self, kind, target, check_inputs):
        key = target.relative_to(self.root).as_posix()
        completed = self.state["completed"]
        replay = self.index < len(completed)
        if replay:
            require(completed[self.index] == key, "Hole or wrong comparison order")
        elif not self.live:
            replay = self.resume(kind, target, key)
        self.index += 1
        if replay:
            yield target, True
            return
        require(not os.path.lexists(target), "Unexpected existing stage")
        pending = self.pending(kind)
        self.state["active"] = dict(target=key, kind=kind, observed={})
        self.checkpoint()
        yield pending, False
        # Seal immediately after the native checks, before scanning prior files
        # and rechecking large inputs. A stop during either scan needs no rerun.
        new = inventory(self.root, pending)
        require(self.state["active"]["observed"].items() <= new.items(), "Evidence changed during observation")
        self.state["active"]["ready"] = new
        self.checkpoint()
        check_inputs()
        self.publish(target)
        self.checkpoint()


@contextmanager
def session(args):
    if not args.resumable and args.resume is None:
        yield None
        return
    plain(args.output, True)
    with exclusive(args.output, args.resume):
        journal = Journal(args.output, args.resume)
        try:
            yield journal
            require(journal.live and journal.state["status"] == "finished", "Incomplete comparison schedule")
        except BaseException as error:
            # An external process-tree stop does not unwind the runner. An
            # ordinary failure (even native exit 75) must never permit a retry.
            if journal.live or isinstance(error, subprocess.CalledProcessError):
                journal.state["status"] = "failed"
                journal.checkpoint()
            raise

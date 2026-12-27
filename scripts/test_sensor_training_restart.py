"""Synthetic native journaling only. Never use a real executable, guard, or study."""

import contextlib
import ctypes
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import run_sensor_feeding_pair as pair
from sensor_feeding_replay import PATCH, varint
from test_sensor_feeding_pair import receipt


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def inventory(root):
    return {p.relative_to(root): None if p.is_dir() else pair.sha256(p) for p in root.rglob("*")}


def sample(profile):
    # Reuse the small wire fixture. Add the same source and world fields the
    # independent reader requires at the interrupted control V3 policy 3.
    from compression import zstd

    wire = receipt()
    start = wire.index(PATCH)
    body = json.loads(wire[start:])
    body["header"].update(world_tick=7, phase="Sealed", sensor_profile=dict(profile=profile))
    body["pre_action"]["perception"]["base"]["sensor_profile"] = profile
    encoded = json.dumps(body, separators=(",", ":")).encode()
    prefix = varint(2) + varint(40) + pair.transfer.REVISION.encode() + varint(3)
    return zstd.compress(prefix + wire[:start - len(varint(len(wire) - start))] + varint(len(encoded)) + encoded)


class GuardProcess(unittest.TestCase):
    def test_windows_wait_is_read_only_and_catches_live_descendant(self):
        kernel = Mock()
        kernel.OpenProcess.return_value = 64
        kernel.WaitForSingleObject.return_value = 258  # WAIT_TIMEOUT
        with (patch.object(pair.os, "name", "nt"),
              patch.object(ctypes, "WinDLL", return_value=kernel, create=True),
              patch.object(pair.os, "kill") as kill):
            self.assertFalse(pair.stopped_process(7, ["fixture.out"]))
            kernel.CreateFileW.assert_not_called()
            kernel.WaitForSingleObject.return_value = 0
            kernel.CreateFileW.return_value = ctypes.c_void_p(-1).value
            self.assertFalse(pair.stopped_process(7, ["fixture.out"]))
            kernel.CreateFileW.return_value = 77
            self.assertTrue(pair.stopped_process(7, ["fixture.out"]))
            kill.assert_not_called()


@unittest.skipUnless(sys.version_info >= (3, 14), "native sensor journal requires stdlib Zstandard")
class TransferRestart(unittest.TestCase):
    job = "control-v3-03-train"

    def setUp(self):
        self.lab = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.lab / "native"
        self.source.mkdir()
        self.bins = self.lab / "pinned" / "bin"
        self.bins.mkdir(parents=True)
        self.root, self.guard = self.lab / "study", self.lab / "practice.run.json"
        self.folder = self.root / "control" / "v3" / "03-862784-feeding"
        self.inputs = ["--source", str(self.source), "--bin-dir", str(self.bins), "--output", str(self.root)]
        self.calls, self.fail_at, self.diverge = [], self.job, False
        pins = {}
        for name in pair.PROGRAMS:
            path = self.bins / (name + ".exe")
            path.write_bytes(name.encode())
            pins[name] = pair.sha256(path)
        self.enterContext(patch.object(pair.transfer, "PINS", pins))
        self.enterContext(patch.object(pair, "require_lab_output"))
        self.enterContext(patch.object(pair.subprocess, "CREATE_NO_WINDOW", 0, create=True))
        self.enterContext(patch.object(pair, "training_revision", return_value=pair.transfer.REVISION))
        self.enterContext(patch.object(pair, "stopped_process", return_value=True))
        self.enterContext(patch.object(pair.subprocess, "run", side_effect=self.dispatch))
        self.enterContext(patch.object(pair, "founder", side_effect=lambda d, *_: dict(
            actor_sha256="a", critic_sha256="v", asset_sha256=d.parent.name)))
        self.enterContext(patch.object(pair, "audit_cycle", side_effect=self.cycle))
        self.enterContext(patch.object(pair, "audit_checkpoint", side_effect=lambda d, lane, plan, row, cp, *_:
                                      dict(path=str(cp), sha256=pair.sha256(cp))))
        self.wire = sample(pair.PROFILES["v3"][0])
        self.stop(self.guard)
        self.assertEqual(self.calls[-1][0], self.job)
        self.assertEqual(sum(j.endswith("-replay") for j, _ in self.calls), 7)
        self.calls.clear()

    def invoke(self, mode, guard):
        args = [mode, *self.inputs]
        if guard:
            args += ["--lab-root", str(self.lab), "--interruption", str(guard)]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            pair.main(args)
        return out.getvalue()

    def stop(self, path, previous=None):
        mode = "transfer-resume" if previous else "transfer-train"
        cmd = ["python.exe", "-B", str(self.source / "scripts/run_sensor_feeding_pair.py"), mode, *self.inputs]
        if previous:
            cmd += ["--lab-root", str(self.lab), "--interruption", str(previous)]
        begin = time.time_ns()
        with self.assertRaises(InterruptedError):
            self.invoke(mode, previous)
        end = time.time_ns()
        write(path, dict(directory=str(self.source), cmd=cmd, pending_ns=begin, begin_ns=begin, end_ns=end,
                         elapsed_seconds=round((end - begin) / 1e9, 2), exit_code=75, pid=1447))
        self.fail_at = None

    def dispatch(self, cmd, *, stdout, cwd, env, **kwargs):
        label = Path(stdout.name).stem
        self.calls.append((label, cmd))
        self.assertEqual(cwd, self.source)
        self.assertEqual(Path(cmd[0]).parent, self.root / "bin")
        self.assertEqual({k: env[k] for k in pair.ENV}, pair.ENV)
        mode = cmd[1]
        if mode == "--initialize-founder":
            proof = Path(cmd[3])
            proof.mkdir()
            (proof / "trained.alife-foundation").write_bytes(b"founder")
        if mode in ("--cycle", "--resume-cycle"):
            directory = Path(cmd[2 if mode == "--cycle" else 3])
            directory.mkdir()
            lane = directory.parent.name
            previous = directory.parent / "construction-only" if mode == "--cycle" else Path(cmd[2])
            (directory / "initial.alife-foundation").write_bytes((previous / "trained.alife-foundation").read_bytes())
            seed = int(cmd[cmd.index("--seed") + 1])
            write(directory / "scenario.json", dict(sensor_profile=pair.PROFILES[lane][0], world_seed=seed,
                  founder_seed_base=862781, lesson="feeding", teacher_cue_tokens=[],
                  food_need_initialization=dict(condition="newborn_v1")))
            if label.startswith(self.job):
                (directory / "phase.txt").write_text("collection-complete")
                replay = directory / "replay"
                replay.mkdir()
                manifest = []
                for i in range(257):
                    data = self.wire if not self.diverge or i != 256 else b"different bootstrap"
                    (replay / f"replay-{i:012d}.bin.zst").write_bytes(data)
                    manifest.append(dict(record_index=i, tick=7, encoded_bytes=len(self.wire), digest=[1] * 32))
                write(directory / "replay-manifest.json", manifest)
                write(directory / "world.json", dict(unfinished=True))
            if label == self.fail_at:
                raise InterruptedError("synthetic foreground stop")
            write(directory / "cycle.json", {})
            (directory / "trained.alife-foundation").write_text(str(seed) + lane)
        elif mode == "--import-current":
            Path(cmd[-1]).write_bytes(b"frozen")
        elif mode == "--export-current-actor":
            Path(cmd[-1]).mkdir()
            write(Path(cmd[-1]) / "actor-export.json", {})
        if label == self.fail_at:
            raise InterruptedError("synthetic foreground stop")
        stdout.write(b"{}")
        return Mock(returncode=0)

    @staticmethod
    def cycle(directory, previous, proof, row, profile, native, **kwargs):
        scene = pair.read_journal(directory / "scenario.json")
        del scene["sensor_profile"]
        return dict(initial_sha256="original", actor_sha256="actor", critic_sha256="value",
                    actor_step=2, critic_step=2, scene=scene, replay=dict(source_revision=pair.transfer.REVISION,
                    trained=dict(probe=dict(completed_epochs=2, actor_updates=2, critic_updates=2))))

    def audit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            pair.main(["audit", "--frozen", str(self.root)])

    def test_exact_prefix_and_separate_recollection_then_offline_audit(self):
        original = inventory(self.root)
        self.assertIn(self.job, self.invoke("transfer-check", self.guard))
        self.assertFalse(self.calls)
        self.assertEqual(original, inventory(self.root))
        self.invoke("transfer-resume", self.guard)
        self.assertEqual(sum(c[1] in ("--cycle", "--resume-cycle") for _, c in self.calls), 21)
        first, cmd = self.calls[0]
        self.assertEqual(first, self.job + "-attempt-02")
        replacement = self.folder.with_name(self.folder.name + "-attempt-02")
        self.assertEqual(cmd[1:4], ["--resume-cycle", str(self.folder.parent / "02-862783-feeding"), str(replacement)])
        self.assertEqual(cmd[-6:], ["--sampling-temperature", "1.0", "--seed", "862784", "--lesson", "feeding"])
        self.assertEqual(dict(self.calls)["control-v3-04-train"][2], str(replacement))
        now = inventory(self.root)
        self.assertEqual({p: now[p] for p in original}, original)
        self.assertEqual(len(pair.read_journal(self.root / "frozen.json")), 4)
        self.calls.clear()
        with self.assertRaises(ValueError):
            self.invoke("transfer-resume", self.guard)
        self.guard.unlink()
        self.audit()
        self.assertFalse(self.calls)
        (self.folder / "world.json").write_text("changed")
        with self.assertRaises(ValueError):
            self.audit()

    def test_no_next_command_if_even_bootstrap_differs(self):
        self.diverge = True
        with self.assertRaisesRegex(ValueError, "changed replay"):
            self.invoke("transfer-resume", self.guard)
        with self.assertRaisesRegex(ValueError, "changed replay"):
            self.invoke("transfer-resume", self.guard)
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((self.root / "frozen.json").exists())

    def test_second_stop_requires_fresh_linked_guard(self):
        second = self.lab / "resume.run.json"
        self.fail_at = self.job + "-attempt-02"
        self.stop(second, self.guard)
        self.calls.clear()
        with self.assertRaises(ValueError):
            self.invoke("transfer-resume", self.guard)
        self.assertFalse(self.calls)
        self.invoke("transfer-resume", second)
        self.assertEqual(self.calls[0][0], self.job + "-attempt-03")
        self.calls.clear()
        self.audit()
        self.assertFalse(self.calls)

    def reject(self):
        with self.assertRaises((ValueError, OSError)):
            self.invoke("transfer-resume", self.guard)
        self.assertFalse(self.calls)
        self.assertFalse((self.root / "training-stops").exists())

    def test_wrong_guard_live_process_source_or_binary_never_launch(self):
        original = pair.read_journal(self.guard)
        cmd = original["cmd"]
        late = (self.root / "plan.json").stat().st_mtime_ns + 1
        for change in (dict(exit_code=1), dict(pid=0), dict(end_ns=original["begin_ns"]),
                       dict(begin_ns=late, elapsed_seconds=(original["end_ns"] - late) / 1e9),
                       dict(cmd=cmd + ["--first-seed", "1"]), dict(cmd=cmd[:-1] + [str(self.lab / "other")]),
                       dict(cmd=cmd[:2] + ["other.py", *cmd[3:]]), dict(cmd=[*cmd[:3], "run", *cmd[4:]])):
            with self.subTest(change=change):
                write(self.guard, {**original, **change})
                self.reject()
        write(self.guard, original)
        with patch.object(pair, "stopped_process", return_value=False):
            self.reject()
        with patch.object(pair, "training_revision", return_value="0" * 40):
            self.reject()
        (self.bins / "train_n2048_care.exe").write_bytes(b"substituted")
        self.reject()

    def test_failure_or_other_outputs_are_not_interruption_evidence(self):
        for name in ("failure.json", "stall.json", "runtime-performance-failed.json", "cycle.json",
                     "trained.alife-foundation", "critic-residual-update.json", "actor-checkpoint.json"):
            with self.subTest(name=name):
                path = self.folder / name
                write(path, {})
                self.reject()
                path.unlink()
        for name in ("extra", "frozen.json", "logs/control-v1-04-train.out", "control/v3/03-evidence.json",
                     "control/v3/03-862784-feeding-attempt-02", "control/v3/interrupted-original"):
            with self.subTest(name=name):
                path = self.root / name
                write(path, {})
                self.reject()
                path.unlink()
        (self.root / "logs" / (self.job + ".err")).write_text("native error")
        self.reject()

    def test_moved_or_altered_prefix_and_partial_inputs_are_rejected(self):
        attacks = [(self.root / "control/v1/03-evidence.json", b"{}"),
                   (self.root / "logs/control-v3-02-replay.out", b"wrong"),
                   (self.root / "logs/control-v3-02-train.json", b'{"exit":0}'),
                   (self.folder / "initial.alife-foundation", b"unrelated"),
                   (self.folder / "scenario.json", json.dumps(dict(
                       pair.read_json(self.folder / "scenario.json"), world_seed=1)).encode()),
                   (self.folder / "replay-manifest.json", b"[]"),
                   (self.folder / "replay/replay-000000000256.bin.zst", None)]
        for path, changed in attacks:
            with self.subTest(path=path):
                old, stamp = path.read_bytes(), path.stat().st_mtime_ns
                if changed is None:
                    path.unlink()
                else:
                    path.write_bytes(changed)
                    os.utime(path, ns=(stamp, stamp))
                self.reject()
                path.write_bytes(old)
                os.utime(path, ns=(stamp, stamp))
        self.assertIn(self.job, self.invoke("transfer-check", self.guard))

    def test_native_inspection_stop_never_recollects_successful_training(self):
        second = self.lab / "inspect.run.json"
        self.fail_at = "control-v3-03-replay"
        self.stop(second, self.guard)
        self.calls.clear()
        self.invoke("transfer-resume", second)
        self.assertEqual(self.calls[0][0], "control-v3-03-replay-attempt-02")
        self.assertEqual(self.calls[0][1][1], "--inspect-cycle")
        self.assertEqual(sum(c[1] in ("--cycle", "--resume-cycle") for _, c in self.calls), 20)
        self.calls.clear()
        self.audit()
        self.assertFalse(self.calls)

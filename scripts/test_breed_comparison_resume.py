"""Synthetic foreground stops. No lab, production files or GPU are opened."""
from contextlib import contextmanager, redirect_stdout
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import check_breed_promotion as gate
from test_check_breed_promotion import arm, candidate, native_export


CASES = [f"suite-{i:02d}" for i in range(14)]


def legacy_export():
    source, breed, receipt = native_export()
    source["residents"][0]["gpu_last_trigger"] = receipt["gpu_last_trigger"] = "FatigueThreshold"
    source["residents"][0]["gpu_cycles_completed"] = receipt["gpu_cycles_completed"] = 2
    breed["origin"]["completed_sleep_cycles"] = 2
    source["world_epoch"] = dict(run=dict(resumed=False), publication=dict(protocol_evidence="legacy-declaration"))
    receipt.update(world_epoch=source["world_epoch"], source_kind="legacy-epoch")
    return source, breed, receipt


def exercise(root, argv, stop=None, change=None):
    """Run the real CLI, order, validations and scorer against deterministic doubles."""
    source, breed, receipt = legacy_export()
    adapter = {k: "fixture" for k in ("driver_digest", "feature_digest", "limits_digest",
                                      "gpu_layout_version", "backend_version")}
    adapter.update(backend_api="vulkan", adapter_name="NVIDIA fixture", vendor_id=0x10DE, device_id=1)
    occupied = False
    counts = {}

    def event(kind, role):
        counts[kind] = counts.get(kind, 0) + 1
        with (root / "calls").open("a") as stream:
            stream.write(f"{kind} {role}\n")
        if stop == f"{kind}-{counts[kind]}":
            os._exit(75)  # Only in a disposable Python subprocess.

    @contextmanager
    def gpu():
        nonlocal occupied
        assert not occupied
        occupied = True
        try:
            yield
        finally:
            occupied = False

    access = SimpleNamespace(ROOT=root, lab_gpu=gpu)
    manifest = root / "catalog" / "breed.json"

    def subject(path):
        if path == manifest:
            return dict(candidate(), source_sha256=gate.sha(path))
        assert path == "parent"
        return dict(role="parent", source_sha256=gate.PARENT, parent_sha256=gate.PARENT,
                    nonzero_lifetime_weights=0, selected_adult=None)

    def export(command):
        if command[1] == "island":
            stream = io.BytesIO()
            capture(command, stream, True)
            return stream.getvalue()
        assert occupied and command[1] == "select"
        event("select", "original")
        pending = command[6]
        (pending / "assets").mkdir(parents=True)
        (pending / "assets" / "bank").write_bytes(b"bank")
        gate.write(pending / "breed.json", breed)
        return json.dumps(receipt)

    @contextmanager
    def panel(exe, parent, path, slots, g4):
        assert occupied
        actor = dict(subject(path), birth_tick=3074, organism_id=3)
        event("panel", actor["role"])
        loaded = dict(schema="qualia.breed.panel.v1", world_tick=3074, revision="0", subject=actor,
                      hardware=adapter, sampler=dict(counter=0, seed=3 if change == "sampler" else 4, temperature=.2),
                      admitted_wave_slots=slots, topology_blake3="graph")
        yield SimpleNamespace(slots=slots), loaded

    def suite(exe, path, case, seeds, *args, **kwargs):
        assert occupied and seeds[0] in gate.DEV
        if case == CASES[2]:
            event("suite", subject(path)["role"])
        result = dict(condition="fixed", atoms=[True], unresolved=None, forbidden=False)
        summary = dict(unresolved_count=0, forbidden_count=0, calibrated_v2_pct=75.0, rooms=1)
        return case, {str(seeds[0]): dict(outcomes={"room": result}, summary=summary)}, None

    def lab(path, expected=None):
        assert path == root
        g4 = SimpleNamespace(ALL_SUITES=CASES, eval_one_suite=suite)
        return "parent", root, 98.33, g4, dict, access, [root / "protocol"]

    def capture(command, stdout, check):
        assert occupied and check and command[1] == "island" and command[-1] == "18000"
        actor = subject(command[3])
        event("island", actor["role"])
        if change == "failure":
            raise subprocess.CalledProcessError(75, command)
        life = dict(generation=1, meals=0, last_meal_tick=None, alive=True, ate_after_sleep=False,
                    premature_reproductive_drive=False)
        report = dict(schema="alife.generational_survivor_graduation.v1", checkpoint_sha256=actor["source_sha256"],
                      seed=int(command[4]), habitat="island", founders_requested=4, adult_founders=False,
                      natural_supplies=True, mutations_disabled=True, ticks_requested=18000, ticks_executed=18000,
                      execution_backend="gpu_authoritative", runtime_errors=[], extinct_at_tick=None,
                      effective_hatch_limit=24, eat_interaction_protocol=gate.rooms.EAT_INTERACTION_PROTOCOL,
                      hardware=dict(adapter, device_id=2 if change == "device" else 1),
                      ecology=dict(initial_edible_foods=gate.survival.INITIAL_EDIBLE_FOODS, ecology_collapsed=False,
                                   island_supplies=dict(food_replenishments=0, toy_replenishments=0)),
                      individuals={str(i): life for i in range(4)},
                      generations=dict(by_generation=[], gen2_born=0, gen3_born=0, alive_at_end=4),
                      survival_and_physiology=dict(meals_eaten=0, eggs_laid=0, eggs_hatched=0))
        data = dict(schema="qualia.breed.island.v1", report=report, opening_blake3="opening",
                    subjects=[dict(actor, organism_id=i, birth_tick=0) for i in range(1, 5)])
        stdout.write(json.dumps(data).encode())
        stdout.flush()
        if stop == "unsealed":
            os._exit(75)

    def mirrored(*args):
        rates = {k: Fraction(1, 3) for k in gate.survival.REFLEX.keys() | gate.survival.TRANSFER.keys()}
        return {side: (rates, dict(deaths=[])) for side in ("L", "R")}

    publish = gate.recovery.Journal.publish

    def checkpoint(self, path):
        if path.name == "island.json":
            event("publish", "island")
        publish(self, path)

    with (patch.object(sys, "argv", [str(Path(gate.__file__).resolve()), *argv]),
          patch.object(sys, "path", sys.path.copy()), patch.dict(sys.modules, lab_gpu_access=access),
          patch.dict(os.environ), patch.multiple(gate, open_lab=lab, panel=panel,
                                                 inspect_source=lambda _: source, survival_rooms=mirrored,
                                                 tier_zero=lambda *_: arm()["tier_zero"]),
          patch.object(gate.rooms, "suite", side_effect=lambda _, seed: {"L": {"food": [seed, change == "layout"]}}),
          patch.object(gate.recovery.Journal, "publish", checkpoint),
          patch.multiple(gate.subprocess, run=capture, check_output=export), redirect_stdout(io.StringIO())):
        gate.main()


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        self.output = root / "measure"
        (root / "exe").write_bytes(b"synthetic executable")
        (root / "protocol").write_bytes(b"public protocol")
        (root / "epoch" / "assets").mkdir(parents=True)
        for name in ("run", "save", "candidates", "receipt", "observations"):
            gate.write(root / "epoch" / f"{name}.json", dict(synthetic=True))
        (root / "catalog" / "assets").mkdir(parents=True)
        (root / "catalog" / "assets" / "bank").write_bytes(b"bank")
        _, breed, receipt = legacy_export()
        gate.write(root / "catalog" / "breed.json", breed)
        gate.write(root / "selection.json", receipt)
        for case in CASES:
            (root / case).mkdir()
            for seed in gate.DEV:
                gate.write(root / case / f"{seed}.json", dict(bindings={"room": {}}))
        self.args = ["--exe", str(root / "exe"), "--lab", str(root), "--output", str(self.output),
                     "--snapshot", str(root / "epoch"), "--organism-id", "29", "--verification-seed", "81",
                     "--breed", str(root / "catalog" / "breed.json"), "--selection", str(root / "selection.json")]

    def state(self):
        return gate.read(self.output / "progress.json")["state"]

    def calls(self, kind):
        lines = (self.root / "calls").read_text().splitlines()
        return [line.split()[1] for line in lines if line.startswith(kind + " ")]

    def receipt(self, begin):
        launch = self.state()["launch"]
        path = self.root / f"stop-{begin}.run.json"
        end = time.time_ns()
        gate.write(path, dict(cmd=["py", "-3.14", "-B", launch["script"], *launch["args"]],
                              directory=launch["directory"], pending_ns=begin, begin_ns=begin, end_ns=end,
                              elapsed_seconds=(end - begin) / 1e9, pid=launch["pid"], exit_code=75))
        return path

    def interrupt(self, stop, previous=None):
        mode = ["--resume", str(previous)] if previous else ["--resumable"]
        begin = time.time_ns()
        proc = subprocess.run([sys.executable, "-B", __file__, "--stop-fixture", str(self.root), stop,
                               *self.args, *mode], capture_output=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.assertEqual(proc.returncode, 75, proc.stderr.decode(errors="replace"))
        self.assertFalse((self.output / "comparison.json").exists())
        return self.receipt(begin)

    def resume(self, receipt, change=None):
        exercise(self.root, [*self.args, "--resume", str(receipt)], change=change)

    def test_serial_recovery_preserves_completed_units_and_exact_scores_through_two_stops(self):
        first = self.interrupt("island-3")
        self.assertEqual(len(self.state()["completed"]), 5)
        room = self.output / "round-1" / "53047" / "candidate" / "rooms.json"
        original = room.read_bytes(), room.stat().st_mtime_ns
        second = self.interrupt("suite-2", first)
        partial = self.output / "attempt-0002.rooms.partial" / "suite-00.json"
        saved = partial.read_bytes()
        with self.assertRaises(ValueError):
            self.resume(first)
        with self.assertRaises(SystemExit) as held:
            self.resume(second)
        self.assertEqual(held.exception.code, 3)
        self.assertEqual((room.read_bytes(), room.stat().st_mtime_ns), original)
        self.assertEqual(partial.read_bytes(), saved)
        self.assertEqual(self.calls("select"), ["original"])
        order = [role for n in range(3) for i in range(2) for role in gate.order(n, i)]
        self.assertEqual(self.calls("island"), order[:3] + order[2:])
        self.assertEqual(self.calls("panel"), order[:5] + order[4:])
        state = self.state()
        self.assertEqual(len(state["interruptions"]), 2)
        self.assertEqual(state["status"], "finished")
        completed = []
        for number in (1, 2, 3):
            for position, seed in enumerate((21419, 53047)):
                roles = ("parent", "candidate") if (number + position) % 2 else ("candidate", "parent")
                for role in roles:
                    key = f"round-{number}/{seed}/{role}"
                    completed.extend([key, key + "/island.json"])
            completed.append(f"round-{number}/summary.json")
        self.assertEqual(state["completed"], completed + ["comparison.json"])
        self.assertEqual(state["files"], gate.recovery.inventory(self.output))
        report = gate.read(self.output / "comparison.json")
        self.assertEqual(report["provenance"]["source_kind"], "legacy-epoch")
        self.assertEqual(report["provenance"]["evidence_scope"], "private")
        self.assertEqual((report["rounds"], report["tier_expansion"], report["official"]), (3, "held", False))
        self.assertEqual(gate.read(room)["L"]["ratios"]["eat"], "1/3")
        with self.assertRaises(ValueError):
            self.resume(second)
        baseline = self.root / "uninterrupted"
        args = [str(baseline) if x == str(self.output) else x for x in self.args]
        with self.assertRaises(SystemExit) as held:
            exercise(self.root, args)
        self.assertEqual(held.exception.code, 3)
        for name in ["comparison.json", *[f"round-{n}/summary.json" for n in range(1, 4)]]:
            self.assertEqual((self.output / name).read_bytes(), (baseline / name).read_bytes())

    def test_guard_must_identify_actual_invocation_and_unchanged_prefix(self):
        guard = self.interrupt("island-2")
        original = gate.read(guard)
        for fields in (dict(exit_code=1), dict(exit_code=True), dict(pid=0), dict(pid=original["pid"] + 999999),
                       dict(cmd=original["cmd"][:-1]), dict(cmd=["py", "-3.14", "-B", "other.py", *self.args]),
                       dict(directory="elsewhere"), dict(begin_ns=1, pending_ns=1, elapsed_seconds=0)):
            guard.write_text(json.dumps(dict(original, **fields)))
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "guard|Guard"):
                self.resume(guard)
        guard.write_text(json.dumps(original))
        first = self.output / "round-1" / "21419" / "parent"
        for path in (first / "admission.json", first / "suite-00.json", first / "island.json",
                     self.output / "inputs.json", self.root / "exe",
                     self.root / "epoch" / "save.json", self.root / "selection.json",
                     self.root / "catalog" / "assets" / "bank", self.root / "protocol"):
            old = path.read_bytes()
            path.write_bytes(old + b" ")
            with self.subTest(file=path.name), self.assertRaises(ValueError):
                self.resume(guard)
            path.write_bytes(old)
        island = first / "island.json"
        old = island.read_bytes()
        island.unlink()
        with self.assertRaises(ValueError):
            self.resume(guard)
        island.write_bytes(old)
        (self.output / "round-3").mkdir()
        with self.assertRaises(ValueError):
            self.resume(guard)
        (self.output / "round-3").rmdir()
        with self.assertRaisesRegex(ValueError, "inputs or protocol"):
            self.resume(guard, "layout")
        with self.assertRaisesRegex(ValueError, "settings"):
            exercise(self.root, [*self.args, "--slots", "31", "--resume", str(guard)])
        with (self.output / "progress.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "journal"):
            self.resume(guard)
        self.assertEqual(len(self.calls("panel")), 2)
        self.assertEqual(len(self.calls("island")), 2)

    def test_another_writer_cannot_claim_the_same_comparison(self):
        self.output.mkdir()
        with gate.recovery.exclusive(self.output, None):
            with self.assertRaises(OSError), gate.recovery.exclusive(self.output, True):
                self.fail("Two writers admitted")
        with gate.recovery.exclusive(self.output, True):
            pass

    def test_stop_after_directory_rename_only_replays_the_published_unit(self):
        self.output.mkdir()
        begin = time.time_ns()
        target = self.output / "round-1" / "21419" / "parent"
        args = [str(Path(gate.__file__).resolve()), *self.args, "--resumable"]
        with patch.object(sys, "argv", args):
            gate.write(self.output / "inputs.json", {"version": 1})
            journal = gate.recovery.Journal(self.output, None)
            journal.prepare({"version": 1})

            def rename_before_stop(path):
                path.parent.mkdir(parents=True)
                journal.pending("rooms").rename(path)

            with patch.object(journal, "publish", rename_before_stop):
                with journal.stage("rooms", target, lambda: None) as (work, replay):
                    self.assertFalse(replay)
                    work.mkdir()
                    gate.write(work / "rooms.json", {"synthetic": True})
            guard = self.receipt(begin)
        restarted = gate.recovery.Journal(self.output, guard)
        restarted.prepare({"version": 1})
        with restarted.stage("rooms", target, lambda: self.fail("reran immutable result")) as (path, replay):
            self.assertTrue(replay)
            self.assertEqual(path, target)
        self.assertEqual(restarted.state["completed"], ["round-1/21419/parent"])

    def test_native_exit_75_is_a_permanent_failure(self):
        begin = time.time_ns()
        with self.assertRaises(subprocess.CalledProcessError):
            exercise(self.root, [*self.args, "--resumable"], change="failure")
        self.assertEqual(self.state()["status"], "failed")
        with self.assertRaisesRegex(ValueError, "Failed or finished"):
            self.resume(self.receipt(begin))
        self.assertEqual(len(self.calls("island")), 1)

    def test_first_interrupted_admission_already_pins_the_sampler(self):
        guard = self.interrupt("suite-1")
        self.assertEqual(self.state()["completed"], [])
        with self.assertRaisesRegex(ValueError, "sampler"):
            self.resume(guard, "sampler")
        self.assertEqual(self.state()["status"], "failed")
        self.assertEqual(self.calls("island"), [])

    def test_hole_in_unfinished_panel_is_preserved_as_invalid(self):
        guard = self.interrupt("suite-1")
        path = self.output / "attempt-0001.rooms.partial" / "suite-00.json"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing partial"):
            self.resume(guard)
        self.assertEqual(self.calls("panel"), ["parent"])

    def test_changed_adapter_on_resumed_island_fails_closed(self):
        guard = self.interrupt("island-1")
        with self.assertRaisesRegex(ValueError, "Island"):
            self.resume(guard, "device")
        self.assertEqual(self.state()["status"], "failed")

    def test_unsealed_complete_native_result_cannot_be_rerolled(self):
        guard = self.interrupt("unsealed")
        with self.assertRaisesRegex(ValueError, "Unsealed"):
            self.resume(guard)
        self.assertEqual(len(self.calls("island")), 1)

    def test_sealed_native_result_survives_interruption_during_publication(self):
        guard = self.interrupt("publish-1")
        with self.assertRaisesRegex(ValueError, "sampler"):
            self.resume(guard, "sampler")
        self.assertTrue((self.output / "round-1" / "21419" / "parent" / "island.json").is_file())
        self.assertEqual(len(self.calls("island")), 1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stop-fixture"]:
        exercise(Path(sys.argv[2]), sys.argv[4:], stop=sys.argv[3])
    else:
        unittest.main()

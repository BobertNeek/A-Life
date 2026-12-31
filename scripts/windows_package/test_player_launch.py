"""Exercise the packaged Play command in an isolated profile, without an executable."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


SHELL = shutil.which("powershell.exe" if os.name == "nt" else "pwsh")
RUNNER = Path(__file__).resolve().parents[1] / "run_windows_production_voxel_package.ps1"
PLAY_CMD = Path(__file__).resolve().parent / "Play Qualia.cmd"
ALREADY_RUNNING_EXIT = 75
STUB_SOURCE = """import json, os, pathlib, sys, time

args = sys.argv[1:]
events = pathlib.Path(os.environ["QUALIA_TEST_EVENTS"])
events.mkdir(parents=True, exist_ok=True)
pid = os.getpid()
(events / f"started-{pid}.json").write_text(json.dumps({"pid": pid, "args": args}), encoding="utf-8")

gate = os.environ.get("QUALIA_TEST_GATE")
if gate:
    gate_path = pathlib.Path(gate)
    deadline = time.monotonic() + 20.0
    while not gate_path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)

save_root = os.environ.get("QUALIA_TEST_SAVE_ROOT")
if save_root and "--new-game" in args and "--seed" in args:
    seed = args[args.index("--seed") + 1]
    root = pathlib.Path(save_root)
    root.mkdir(parents=True, exist_ok=True)
    (root / f"phase3-new-game-{seed}.json").write_text(json.dumps({"pid": pid, "seed": seed}), encoding="utf-8")

code = int(os.environ.get("QUALIA_TEST_EXIT_CODE", "0"))
(events / f"finished-{pid}.json").write_text(json.dumps({"pid": pid, "code": code}), encoding="utf-8")
sys.exit(code)
"""


@unittest.skipUnless(SHELL, "PowerShell is required")
class PlayerLaunch(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="Qualia launch ")
        self.addCleanup(scratch.cleanup)
        self.package = Path(scratch.name)
        self.script = self.package / RUNNER.name
        shutil.copyfile(RUNNER, self.script)
        self.root = self.package / "player data"
        self.root.mkdir()
        self._gates = []
        self._procs = []
        self.addCleanup(self._cleanup_children)

    def _cleanup_children(self):
        for gate in self._gates:
            try:
                gate.write_text("go", encoding="utf-8")
            except OSError:
                pass
        for proc in self._procs:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.communicate(timeout=5)
            except Exception:
                if proc.stdout:
                    proc.stdout.close()

    def make_gate(self, name):
        gate = self.package / name
        self._gates.append(gate)
        return gate

    def command(self, *args, host=(), reject=False, dry=True):
        env = os.environ.copy()
        for name in ("ALIFE_RENDER_BENCHMARK_PATH", "ALIFE_GRAPHICS_CAPTURE_DIR", "ALIFE_BACKGROUND_RENDER"):
            env.pop(name, None)
        shell = [SHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", *host]
        result = subprocess.run(
            [*shell, "-File", str(self.script), *(["-DryRun"] if dry else []), "-UiSettings", str(self.root / "ux.json"), *args],
            cwd=self.package, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=30, check=False,
        )
        output = result.stdout.decode(errors="replace")
        if reject:
            self.assertNotEqual(result.returncode, 0, output)
            return output
        self.assertEqual(result.returncode, 0, output)
        return next(line for line in output.splitlines() if line.startswith("& "))

    def test_play_announces_the_actual_world_choice_before_startup(self):
        # The empty fixture has no executable. Exercise ordinary Play through
        # its first message without starting a renderer or creating a save.
        def opening(*args):
            lines = self.command("-Play", *args, reject=True, dry=False)
            self.assertIn("package executable is missing", lines)
            return lines.split("package executable is missing")[0]

        first = opening()
        self.assertIn("Creating your first Island", first)
        self.assertIn("Keep this window open", first)
        self.assertIn("Press ? for the field guide", first)
        self.assertNotIn("failure stops learned actions", first)
        self.assertNotIn("Package command:", first)
        self.assertFalse(list(self.root.iterdir()))

        (self.root / "world-slots").mkdir()
        missing = opening()
        self.assertIn("Looking for saved Worlds", missing)
        self.assertNotIn("Creating your first Island", missing)
        (self.root / "phase3-new-game-22.json").write_bytes(b"preserve")
        self.assertIn("Opening your last saved Island", opening())
        smoke = opening("-SmokeSeconds", "1")
        self.assertNotIn("Keep this window open", smoke)
        self.assertIn("Package command:", smoke)

    def test_ordinary_play_marks_only_automatic_resume(self):
        self.assertIn("--new-game --seed ", self.command("-Play"))
        older = self.root / "phase3-new-game-11.json"
        older.write_bytes(b"older")
        os.utime(older, (1_700_000_000, 1_700_000_000))
        current = self.root / "phase3-new-game-22.json"
        current.write_bytes(b"{broken")
        (self.root / "phase3-new-game-33.headless.json").write_bytes(b"receipt")
        automatic = self.command("-Play")
        self.assertIn("production-voxel --play ", automatic)
        self.assertIn("--resume-seed 22", automatic)
        self.assertNotIn("--new-game", automatic)
        self.assertNotIn("--play", self.command("-ResumeSeed", "22"))
        self.assertEqual(current.read_bytes(), b"{broken")
        self.assertEqual(older.read_bytes(), b"older")

    def test_missing_pointer_preserves_generation_and_managed_worlds(self):
        generation = self.root / ".phase3-new-game-22.json.save-g00001-x.json"
        generation.write_bytes(b"preserve")
        self.assertNotIn("--new-game", self.command("-Play"))
        generation.unlink()
        owned_assets = self.root / ".phase3-new-game-22.assets"
        owned_assets.mkdir()
        sentinel = owned_assets / "sentinel.txt"
        sentinel.write_bytes(b"preserve")
        self.assertNotIn("--new-game", self.command("-Play"))
        self.assertEqual(sentinel.read_bytes(), b"preserve")
        shutil.rmtree(owned_assets)
        other = self.root / "world-slots/world-6/sanctuary.json"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"preserve")
        command = self.command("-Play")
        self.assertIn("production-voxel --play ", command)
        self.assertNotIn("--new-game", command)
        self.assertNotIn("--resume-seed", command)
        self.assertIn("Launcher Island is missing", self.command("-Play", "-RunMode", "headless-max", reject=True))
        self.assertEqual(other.read_bytes(), b"preserve")

    def test_automation_never_requests_interactive_recovery(self):
        (self.root / "phase3-new-game-23.json").write_bytes(b"{broken")
        for args in (("-SmokeSeconds", "1"), ("-RunMode", "headless-max"), ("-RecordPerformance",)):
            with self.subTest(args=args):
                command = self.command("-Play", *args)
                self.assertIn("--resume-seed 23", command)
                self.assertNotIn("--play", command)
        self.assertNotIn("--play", self.command("-Play", host=("-NonInteractive",)))
        if os.name == "nt":
            self.assertNotIn("--play", self.command("-Play", host=("-WindowStyle", "Hidden")))

    def install_fake_package(self):
        manifest = self.package / "crates" / "alife_game_app" / "environment_manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("{}\n", encoding="utf-8")
        shutil.copyfile(PLAY_CMD, self.package / PLAY_CMD.name)
        exe = self.package / "alife_game_app.exe"
        base_python = Path(getattr(sys, "_base_executable", sys.executable))
        if os.name == "nt":
            shutil.copyfile(base_python, exe)
        else:
            exe.write_text(f"#!/bin/sh\nexec {shlex.quote(str(base_python))} \"$@\"\n", encoding="utf-8")
            exe.chmod(0o755)
        (self.package / "production-voxel").write_text(STUB_SOURCE, encoding="utf-8")
        packaged = [
            "package_metadata.json",
            "alife_game_app.exe",
            "crates/alife_game_app/environment_manifest.json",
        ]
        meta = {
            "schema": "alife.fvr08.windows_production_package.v1",
            "default_profile": "MinSpecComfort1080p",
            "minimum_fallback_profile": "MinimumSettings30x30",
            "packaged_paths": packaged,
            "sha256": {
                rel: hashlib.sha256((self.package / rel).read_bytes()).hexdigest().upper()
                for rel in packaged if rel != "package_metadata.json"
            },
        }
        (self.package / "package_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def stub_env(self, events, *, gate=None, save_root=None, exit_code=0):
        env = os.environ.copy()
        for key in list(env):
            if key.upper() in (
                "ALIFE_RENDER_BENCHMARK_PATH",
                "ALIFE_GRAPHICS_CAPTURE_DIR",
                "ALIFE_BACKGROUND_RENDER",
                "PSMODULEPATH",
            ):
                env.pop(key, None)
        base_python = Path(getattr(sys, "_base_executable", sys.executable))
        py_dirs = [str(base_python.parent), str(Path(sys.base_prefix))]
        env["PATH"] = os.pathsep.join(py_dirs) + os.pathsep + env.get("PATH", "")
        env["PYTHONHOME"] = str(Path(sys.base_prefix))
        env["QUALIA_TEST_EVENTS"] = str(events)
        env["QUALIA_TEST_EXIT_CODE"] = str(exit_code)
        if gate is not None:
            env["QUALIA_TEST_GATE"] = str(gate)
        else:
            env.pop("QUALIA_TEST_GATE", None)
        if save_root is not None:
            env["QUALIA_TEST_SAVE_ROOT"] = str(save_root)
        else:
            env.pop("QUALIA_TEST_SAVE_ROOT", None)
        return env

    def spawn_runner(self, *args, env, host=(), use_cmd=False):
        if use_cmd:
            comspec = os.environ.get("ComSpec", "cmd.exe")
            argv = [comspec, "/d", "/c", str(self.package / PLAY_CMD.name), *args]
        else:
            argv = [SHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", *host, "-File", str(self.script), *args]
        proc = subprocess.Popen(
            argv, cwd=self.package, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._procs.append(proc)
        return proc

    def wait_events(self, events, pattern, count, timeout=15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            found = sorted(events.glob(pattern))
            if len(found) >= count:
                return [json.loads(p.read_text(encoding="utf-8")) for p in found]
            time.sleep(0.02)
        self.fail(f"Timed out waiting for {count} {pattern} in {events}")

    def release_gate(self, gate, events, expected_finished):
        gate.write_text("go", encoding="utf-8")
        if expected_finished > 0:
            self.wait_events(events, "finished-*.json", expected_finished)

    def test_double_play_blocks_competing_first_and_resumed_worlds(self):
        self.install_fake_package()
        crash_summary = self.package / "diagnostics" / "fvr08_acceptance" / "crash_summary.md"

        # 1) First launch: staggered second click while first Island is still starting up.
        events1 = self.package / "events-first"
        gate1 = self.make_gate("gate-first")
        env1 = self.stub_env(events1, gate=gate1, save_root=self.root)
        p1 = self.spawn_runner("-Play", "-UiSettings", str(self.root / "ux.json"), env=env1)
        self.wait_events(events1, "started-*.json", 1)

        # Use an aliased path spelling for the same profile (mixed case + ./ on Windows).
        alias_dir = "PLAYER DATA/./ux.json" if os.name == "nt" else "player data/./ux.json"
        p2 = self.spawn_runner("-Play", "-UiSettings", alias_dir, env=env1)
        out2, _ = p2.communicate(timeout=20)
        text2 = out2.decode(errors="replace")
        self.assertEqual(p2.returncode, ALREADY_RUNNING_EXIT, text2)
        self.assertIn("already opening or running", text2)
        self.assertNotIn("Creating your first Island", text2)
        self.assertFalse(crash_summary.exists())
        self.assertEqual(len(list(events1.glob("started-*.json"))), 1)

        self.release_gate(gate1, events1, 1)
        out1, _ = p1.communicate(timeout=20)
        self.assertEqual(p1.returncode, 0, out1.decode(errors="replace"))
        saves = sorted(self.root.glob("phase3-new-game-*.json"))
        self.assertEqual(len(saves), 1, saves)
        seed = saves[0].stem.removeprefix("phase3-new-game-")

        # 2) Returning launch: true simultaneous race at T=0 against the same saved Island.
        events2 = self.package / "events-resume"
        gate2 = self.make_gate("gate-resume")
        env2 = self.stub_env(events2, gate=gate2, save_root=self.root)
        r1 = self.spawn_runner("-Play", "-UiSettings", str(self.root / "ux.json"), env=env2)
        r2 = self.spawn_runner("-Play", "-UiSettings", str(self.root / "ux.json"), env=env2)
        started = self.wait_events(events2, "started-*.json", 1)
        deadline = time.monotonic() + 15.0
        while r1.poll() is None and r2.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.release_gate(gate2, events2, 1)
        results = []
        for p in (r1, r2):
            out, _ = p.communicate(timeout=20)
            results.append((p.returncode, out.decode(errors="replace")))
        results.sort(key=lambda item: item[0])
        self.assertEqual([rc for rc, _ in results], [0, ALREADY_RUNNING_EXIT], results)
        self.assertIn("already opening or running", results[1][1])
        self.assertEqual(len(list(events2.glob("started-*.json"))), 1)
        self.assertIn("--play", started[0]["args"])
        self.assertIn(seed, started[0]["args"])
        self.assertFalse(crash_summary.exists())

        # 3) Real Windows Play Qualia.cmd wrapper against default profile.
        if os.name == "nt":
            events3 = self.package / "events-cmd"
            gate3 = self.make_gate("gate-cmd")
            default_root = self.package / "target" / "artifacts" / "fvr05"
            env3 = self.stub_env(events3, gate=gate3, save_root=default_root)
            c1 = self.spawn_runner(env=env3, use_cmd=True)
            self.wait_events(events3, "started-*.json", 1)
            c2 = self.spawn_runner(env=env3, use_cmd=True)
            out_c2, _ = c2.communicate(timeout=20)
            text_c2 = out_c2.decode(errors="replace")
            self.assertEqual(c2.returncode, ALREADY_RUNNING_EXIT, text_c2)
            self.assertIn("already opening or running", text_c2)
            self.assertNotIn("See README_PACKAGE.md for recovery steps.", text_c2)
            self.release_gate(gate3, events3, 1)
            out_c1, _ = c1.communicate(timeout=20)
            self.assertEqual(c1.returncode, 0, out_c1.decode(errors="replace"))
            self.assertEqual(len(list(events3.glob("started-*.json"))), 1)
            self.assertEqual(len(list(default_root.glob("phase3-new-game-*.json"))), 1)

            # A real launch failure through Play Qualia.cmd still points to recovery steps.
            (self.package / "alife_game_app.exe").unlink()
            c_err = self.spawn_runner(env=env3, use_cmd=True)
            out_err, _ = c_err.communicate(timeout=20)
            text_err = out_err.decode(errors="replace")
            self.assertEqual(c_err.returncode, 1, text_err)
            self.assertIn("See README_PACKAGE.md for recovery steps.", text_err)

    def test_play_lock_recovers_after_crash_and_preserves_other_modes(self):
        self.install_fake_package()
        crash_summary = self.package / "diagnostics" / "fvr08_acceptance" / "crash_summary.md"

        # 1) Hard-killing the PowerShell launcher leaves no stale lock.
        events_kill = self.package / "events-kill"
        gate_kill = self.make_gate("gate-kill")
        env_kill = self.stub_env(events_kill, gate=gate_kill)
        p_killed = self.spawn_runner("-Play", "-UiSettings", str(self.root / "ux.json"), env=env_kill)
        self.wait_events(events_kill, "started-*.json", 1)
        p_blocked = self.spawn_runner("-Play", "-UiSettings", str(self.root / "ux.json"), env=env_kill)
        out_blocked, _ = p_blocked.communicate(timeout=20)
        self.assertEqual(p_blocked.returncode, ALREADY_RUNNING_EXIT, out_blocked.decode(errors="replace"))
        p_killed.kill()
        p_killed.wait(timeout=10)
        self.release_gate(gate_kill, events_kill, 1)
        p_killed.communicate(timeout=10)

        events_after_kill = self.package / "events-after-kill"
        p_after = self.spawn_runner(
            "-Play", "-UiSettings", str(self.root / "ux.json"),
            env=self.stub_env(events_after_kill),
        )
        out_after, _ = p_after.communicate(timeout=20)
        self.assertEqual(p_after.returncode, 0, out_after.decode(errors="replace"))
        self.assertEqual(len(list(events_after_kill.glob("started-*.json"))), 1)

        # 2) Child executable crash releases the lock cleanly.
        events_fail = self.package / "events-fail"
        p_fail = self.spawn_runner(
            "-Play", "-UiSettings", str(self.root / "ux.json"),
            env=self.stub_env(events_fail, exit_code=2),
        )
        out_fail, _ = p_fail.communicate(timeout=20)
        self.assertEqual(p_fail.returncode, 2, out_fail.decode(errors="replace"))
        self.assertTrue(crash_summary.exists())
        events_after_fail = self.package / "events-after-fail"
        p_ok = self.spawn_runner(
            "-Play", "-UiSettings", str(self.root / "ux.json"),
            env=self.stub_env(events_after_fail),
        )
        out_ok, _ = p_ok.communicate(timeout=20)
        self.assertEqual(p_ok.returncode, 0, out_ok.decode(errors="replace"))

        # 3) Separate profiles run concurrently without blocking each other.
        prof_a = self.package / "profile a"
        prof_b = self.package / "profile b"
        prof_a.mkdir()
        prof_b.mkdir()
        events_sep = self.package / "events-sep"
        gate_sep = self.make_gate("gate-sep")
        env_sep = self.stub_env(events_sep, gate=gate_sep)
        pa = self.spawn_runner("-Play", "-UiSettings", str(prof_a / "ux.json"), env=env_sep)
        self.wait_events(events_sep, "started-*.json", 1)
        pb = self.spawn_runner("-Play", "-UiSettings", str(prof_b / "ux.json"), env=env_sep)
        self.wait_events(events_sep, "started-*.json", 2)
        self.release_gate(gate_sep, events_sep, 2)
        for p in (pa, pb):
            out, _ = p.communicate(timeout=20)
            self.assertEqual(p.returncode, 0, out.decode(errors="replace"))

        # 4) While Play holds the profile lock, dry runs, automation and explicit resume still work.
        (self.root / "phase3-new-game-44.json").write_bytes(b"preserve")
        events_hold = self.package / "events-hold"
        gate_hold = self.make_gate("gate-hold")
        p_hold = self.spawn_runner(
            "-Play", "-UiSettings", str(self.root / "ux.json"),
            env=self.stub_env(events_hold, gate=gate_hold),
        )
        self.wait_events(events_hold, "started-*.json", 1)
        try:
            self.assertIn("--resume-seed 44", self.command("-Play"))
            for label, args, host in (
                ("smoke", ("-Play", "-SmokeSeconds", "1"), ()),
                ("preflight", ("-Play", "-Preflight"), ()),
                ("noninteractive", ("-Play",), ("-NonInteractive",)),
                ("explicit-resume", ("-ResumeSeed", "44"), ()),
            ):
                with self.subTest(mode=label):
                    ev = self.package / f"events-{label}"
                    proc = self.spawn_runner(
                        *args, "-UiSettings", str(self.root / "ux.json"),
                        host=host, env=self.stub_env(ev),
                    )
                    out, _ = proc.communicate(timeout=20)
                    self.assertEqual(proc.returncode, 0, out.decode(errors="replace"))
                    self.assertEqual(len(list(ev.glob("started-*.json"))), 1)
        finally:
            self.release_gate(gate_hold, events_hold, 1)
            out_hold, _ = p_hold.communicate(timeout=20)
            self.assertEqual(p_hold.returncode, 0, out_hold.decode(errors="replace"))

        # 5) Interactive recovery (missing pointer + world-slots) still passes --play and blocks double-clicks.
        (self.root / "phase3-new-game-44.json").unlink()
        (self.root / "world-slots").mkdir()
        events_rec = self.package / "events-rec"
        gate_rec = self.make_gate("gate-rec")
        env_rec = self.stub_env(events_rec, gate=gate_rec)
        rec1 = self.spawn_runner("-Play", "-UiSettings", str(self.root / "ux.json"), env=env_rec)
        rec_started = self.wait_events(events_rec, "started-*.json", 1)
        self.assertIn("--play", rec_started[0]["args"])
        self.assertNotIn("--new-game", rec_started[0]["args"])
        self.assertNotIn("--resume-seed", rec_started[0]["args"])
        rec2 = self.spawn_runner("-Play", "-UiSettings", str(self.root / "ux.json"), env=env_rec)
        out_rec2, _ = rec2.communicate(timeout=20)
        text_rec2 = out_rec2.decode(errors="replace")
        self.assertEqual(rec2.returncode, ALREADY_RUNNING_EXIT, text_rec2)
        self.assertIn("already opening or running", text_rec2)
        self.release_gate(gate_rec, events_rec, 1)
        out_rec1, _ = rec1.communicate(timeout=20)
        self.assertEqual(rec1.returncode, 0, out_rec1.decode(errors="replace"))


if __name__ == "__main__":
    unittest.main()

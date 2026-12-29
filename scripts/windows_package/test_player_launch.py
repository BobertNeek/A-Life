"""Exercise the packaged Play command in an isolated profile, without an executable."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SHELL = shutil.which("powershell.exe" if os.name == "nt" else "pwsh")
RUNNER = Path(__file__).resolve().parents[1] / "run_windows_production_voxel_package.ps1"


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


if __name__ == "__main__":
    unittest.main()

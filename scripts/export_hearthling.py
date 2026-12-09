"""Export the production fur groom, skinned meshes and editable Blender asset."""

import os
import shutil
import subprocess
from pathlib import Path

import bpy

root = Path(__file__).resolve().parents[1]
python = os.environ.get("HEARTHLING_PYTHON") or shutil.which("python")
if not python:
    raise RuntimeError(
        "Set HEARTHLING_PYTHON to the Python with the asset build dependencies."
    )
for script in ("build_hearthling_groom.py", "build_hearthling_hero.py"):
    subprocess.run([python, str(root / "scripts" / script)], cwd=root, check=True)
subprocess.run(
    [
        bpy.app.binary_path,
        "-b",
        "--python-exit-code",
        "1",
        "-P",
        str(root / "scripts/render_hearthling_hero.py"),
        "--",
        "editable",
    ],
    cwd=root,
    check=True,
)

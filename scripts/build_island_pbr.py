"""Finish locked island meshes with shared glTF PBR materials.

Run with system Python. --reference extracts the exact review baseline for the
matched-camera Blender renders. --source-root accepts unprocessed source assets.
"""

import argparse
import io
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from build_island_geology import Glb
from finished_island_glb import save
from PIL import Image
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "crates/alife_game_app/assets"
ISLAND = Path("landscape/island-v2")
WILD = Path("creatures/wildlife")
PACK = ASSETS / ISLAND / "materials"
BASE = "8b0425de03186fd362288e23e9ac8766b716774e"
BASE_ASSETS = (
    Path(tempfile.gettempdir())
    / ("island-material-" + BASE[:10])
    / "crates/alife_game_app/assets"
)


def reference():
    marker = BASE_ASSETS / ".source-commit"
    if marker.exists() and marker.read_text() == BASE:
        return BASE_ASSETS
    top = BASE_ASSETS.parents[2]
    top.mkdir(exist_ok=True, parents=True)
    rel = "crates/alife_game_app/assets/"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "assets.zip"
        subprocess.run(
            [
                "git",
                "archive",
                "--format=zip",
                "--output",
                str(archive),
                BASE,
                rel + ISLAND.as_posix(),
                rel + WILD.as_posix(),
            ],
            cwd=ROOT,
            check=True,
        )
        with ZipFile(archive) as z:
            z.extractall(top)
    marker.write_text(BASE)
    return BASE_ASSETS


class Finish(Glb):
    def __init__(self, path):
        super().__init__(path)
        self.replace = {}
        self.removed = set()

    def image(self, i):
        im = self.doc["images"][self.doc["textures"][i]["source"]]
        return Image.open(io.BytesIO(self.view(im["bufferView"]))).copy()

    def set_stream(self, i, array, color=False):
        a = self.doc["accessors"][i]
        if color:
            array = np.c_[np.clip(array[:, :3], 0, 1), np.ones(len(array))]
            array = np.uint8(np.rint(array * 255))
            a.update(componentType=5121, type="VEC4", normalized=True)
        else:
            array = np.asarray(array, "<f4")
        self.replace[a["bufferView"]] = array.tobytes()
        for k in ("min", "max"):
            a.pop(k, None)

    def write(self, path):
        data = bytearray()
        views = []
        remap = {}
        for i, v in enumerate(self.doc["bufferViews"]):
            if i in self.removed:
                continue
            payload = self.replace.get(i, self.view(i))
            remap[i] = len(views)
            data.extend(bytes(-len(data) % 4))
            views.append(dict(v, byteOffset=len(data), byteLength=len(payload)))
            data.extend(payload)
        for a in self.doc["accessors"]:
            a["bufferView"] = remap[a["bufferView"]]
        self.doc["bufferViews"] = views
        self.doc["buffers"] = [{"byteLength": len(data)}]
        save(self.doc, data, path)


def sample_grid(grid, pos):
    return nd.map_coordinates(
        grid,
        [
            (pos[:, 2] + 450) * (len(grid) - 1) / 900,
            (pos[:, 0] + 450) * (len(grid) - 1) / 900,
        ],
        order=1,
        mode="nearest",
    )


def grass(src):
    path = ISLAND / "surface-detail.glb"
    g = Finish(src / path)
    for mesh in g.doc["meshes"]:
        if "meadow" not in mesh["name"].lower():
            continue
        p = mesh["primitives"][0]
        a = p["attributes"]
        f = g.attr(p["indices"]).reshape(-1, 3)
        tint = g.attr(a["COLOR_0"]).copy()
        # The four paired sections and single tip identify the authored blade,
        # leaving the stitched clover leaves and wildflower petals intact.
        candidate = np.flatnonzero((f[:, 1] == f[:, 0] + 1) & (f[:, 2] == f[:, 0] + 3))
        candidate = candidate[candidate + 6 < len(f)]
        start = f[candidate, 0].astype(int)
        keep = ((f[candidate + 6] - start[:, None]) == [6, 7, 8]).all(1)
        blades = start[keep, None] + np.arange(9)
        t = np.array([0, 0, 0.32, 0.32, 0.63, 0.63, 0.85, 0.85, 1])[:, None]
        tint[blades] *= (
            np.array([0.47, 0.62, 0.60]) * (1 - t) + np.array([1.18, 1.055, 0.76]) * t
        )
        g.set_stream(a["COLOR_0"], tint, True)
    g.write(ASSETS / path)


def finish_model(path, dest, *, wild=False):
    """Bake one raw mesh, using the same material layout for partial rebuilds."""
    from build_island_pbr_occlusion import shade
    from build_island_pbr_surfaces import finish_materials

    PACK.mkdir(exist_ok=True, parents=True)
    g = Finish(path)
    if not wild:
        shade(g)
    finish_materials(g, dest, wild)
    if dest.name == "camp_lantern.glb":
        from build_island_lantern import fit_lantern

        fit_lantern(g)
    g.write(dest)
    return [dest.parent / image["uri"] for image in g.doc["images"]]


def models(src):
    for folder in (ISLAND / "sanctuary", ISLAND / "props", WILD):
        for path in sorted((src / folder).glob("*.glb")):
            finish_model(path, ASSETS / folder / path.name, wild=folder == WILD)
            print("PBR", path.stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument(
        "--part", choices=["terrain", "models", "grass", "all"], default="all"
    )
    args = parser.parse_args()
    src = args.source_root or reference()
    if args.reference:
        print(src)
    else:
        if args.part in ("all", "terrain"):
            from build_island_pbr_terrain import terrain

            terrain(src)
        if args.part in ("all", "models"):
            models(src)
        if args.part in ("all", "grass"):
            grass(src)

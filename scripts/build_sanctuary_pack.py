"""Build and register the authored island-v2 sanctuary assets with system Python."""

import io
import json
import tempfile
from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from math import cos, pi, sin, tau
from pathlib import Path

import numpy as np
from build_island_v2_mesh import Asset
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates/alife_game_app/assets/landscape/island-v2/sanctuary"
SURFACES = (
    "Oak",
    "Birch",
    "Orchard",
    "Granite",
    "Moss",
    "Thatch",
    "Timber",
    "Basalt",
    "Loam",
)
SPECIES = (
    "lantern_pear_tree",
    "hearth_oak",
    "autumn_maple",
    "silver_birch",
    "highland_pine",
    "sun_fig_tree",
    "golden_peach_tree",
    "river_willow",
    "coastal_cypress",
)
# Match projected leaf coverage after thinning to half and a quarter of the sprays.
# Open birch foliage and willow curtains need more overlap than dense oak.
CROWN_LOD_SCALE = {
    "hearth_oak": (1.26, 1.56),
    "autumn_maple": (1.30, 1.59),
    "silver_birch": (1.37, 1.78),
    "highland_pine": (1.29, 1.60),
    "river_willow": (1.31, 1.68),
}
LANDMARKS = (
    "hearth_pavilion",
    "wooden_bridge",
    "stepping_stones",
    "lineage_shrine",
    "volcanic_emberstone",
    "trail_cairn",
    "mossy_boulder_a",
    "mossy_boulder_b",
    "bramble_thicket",
)
UP = np.array([0.0, 0.0, 1.0])


def unit(v):
    return np.asarray(v) / max(np.linalg.norm(v), 1e-9)


def direction(angle):
    return np.array([cos(angle), sin(angle), 0.0])


@lru_cache(None)
def tile(name):
    if name in ("AmberPear", "Peach", "Fig"):
        v, u = np.mgrid[0:192, 0:256] / np.array([191, 255])[:, None, None]
        rng = np.random.default_rng(126)
        fleck = rng.normal(0, 1, v.shape)
        blush = (0.5 + 0.5 * np.cos(tau * (u - 0.24))) ** 1.35 * (
            0.45 + 0.55 * np.sin(pi * v)
        )
        base, cheek = {
            "AmberPear": ([209, 144, 47], [249, 178, 45]),
            "Peach": ([247, 191, 92], [218, 92, 75]),
            "Fig": ([121, 86, 116], [95, 47, 85]),
        }[name]
        rgb = np.array(base) + (np.array(cheek) - base) * blush[..., None]
        if name == "Fig":
            rgb += np.maximum(v - 0.64, 0)[..., None] * [205, 170, 50]
        rgb += (2.7 * fleck + 22 * (fleck > 2.3) - 17 * (fleck < -2.15))[..., None]
        buf = io.BytesIO()
        Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).save(
            buf, format="JPEG", quality=90
        )
        return buf.getvalue(), "image/jpeg"
    if name == "Heartwood":
        return (OUT / "source/heartwood.png").read_bytes(), "image/png"
    if name == "HearthFlame":
        return (OUT / "source/hearth-flame.png").read_bytes(), "image/png"
    if name in ("MagmaCrust", "Cinder"):
        return (OUT / "source/fissured-basalt.jpg").read_bytes(), "image/jpeg"
    leaf = name in SPECIES
    patina = name in ("LichenGranite", "LichenBasalt", "RiverShingle")
    source = {
        "LichenGranite": "Granite",
        "LichenBasalt": "Basalt",
        "RiverShingle": "Granite",
        "Bramble": "Orchard",
    }.get(name, name)
    index = (SPECIES if leaf else SURFACES).index(source)
    image = Image.open(OUT / "source" / ("foliage.png" if leaf else "surfaces.jpg"))
    row, col = divmod(index, 3)
    w, h = image.size
    cell = image.crop(
        (col * w // 3, row * h // 3, (col + 1) * w // 3, (row + 1) * h // 3)
    )
    if leaf:
        # Remove isolated tips that belong to a neighbouring specimen.
        arr = np.asarray(cell.convert("RGBA")).copy()
        labels, n = ndimage.label(arr[:, :, 3] > 22)
        if n:
            ids = np.bincount(labels.ravel())[1:]
            keep = ids.argmax() + 1
            mask = ndimage.binary_dilation(labels == keep, iterations=3)
            arr[:, :, 3] *= mask
        cell = Image.fromarray(arr)
        cell = cell.crop(cell.getbbox())
        cell.thumbnail((374, 374), Image.Resampling.LANCZOS)
        tile_image = Image.new("RGBA", (384, 384))
        tile_image.paste(cell, ((384 - cell.width) // 2, (384 - cell.height) // 2))
    else:
        tile_image = cell.crop((5, 5, cell.width - 5, cell.height - 5)).resize(
            (384, 384), Image.Resampling.LANCZOS
        )
        if patina:
            moss = image.crop(
                (w // 3 + 5, h // 3 + 5, w * 2 // 3 - 5, h * 2 // 3 - 5)
            ).resize((384, 384))
            stone = np.tile(np.asarray(tile_image, dtype=float), (1, 2, 1))
            greens = np.tile(np.asarray(moss, dtype=float), (1, 2, 1)) * [
                0.81,
                0.91,
                0.78,
            ]
            rng = np.random.default_rng(351)
            noise = np.zeros(stone.shape[:2])
            for sigma, weight in [(44, 0.90), (16, 0.47), (5, 0.22), (1.2, 0.13)]:
                field = ndimage.gaussian_filter(
                    rng.normal(size=noise.shape), sigma, mode="wrap"
                )
                noise += field / field.std() * weight
            height = 1 - np.arange(384)[:, None] / 383
            edge = (
                height - 0.63 + noise * 0.21 - (0.23 if name == "RiverShingle" else 0)
            )
            mix = np.clip(edge * 12 + 0.5, 0, 1)[..., None]
            stone = stone * [0.83, 0.86, 0.85]
            tile_image = Image.fromarray(
                np.uint8(np.clip(stone * (1 - mix) + greens * mix, 0, 255))
            )
    buf = io.BytesIO()
    tile_image.save(buf, format="PNG" if leaf else "JPEG", quality=92)
    return buf.getvalue(), "image/png" if leaf else "image/jpeg"


class Model:
    """Collect geometry in Blender coordinates (metres, Z up), then export glTF Y up."""

    def __init__(self, name, seed, detail=0):
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.parts = defaultdict(lambda: ([], [], [], [], []))
        self.role = "Body"
        self.detail = detail
        self.sprays = 0
        self.fruit_slots = []

    def geom(self, mat, points, faces, uv=None, color=(1, 1, 1), normals=None):
        points = np.asarray(points, dtype=float)
        faces = np.asarray(faces, dtype=int)
        if normals is None:
            normals = np.zeros_like(points)
            tri = points[faces]
            crosses = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            for k in range(3):
                np.add.at(normals, faces[:, k], crosses)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        if uv is None:
            uv = points[:, :2] * 0.7
        pos, nrm, tex, tint, idx = self.parts[self.role, mat]
        idx.extend(faces + len(pos))
        pos.extend(points)
        nrm.extend(normals)
        tex.extend(uv)
        tint.extend(np.broadcast_to(color, (len(points), 3)).clip(0, 1))

    def tube(
        self, points, radii, mat, sides=8, tint=(1, 1, 1), rugged=0.075, *, limb=False
    ):
        path = np.asarray(points, dtype=float)
        distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        phase = self.rng.uniform(0, tau)
        if self.detail:
            minimum = (
                0.056
                if self.detail == 1
                else (0.068 if self.name == "bramble_thicket" else 0.16)
            )
            if max(radii) < minimum:
                return
            sides = max(4, sides // (2 if self.detail == 1 else 3))
        repeats = max(1, round(tau * max(radii) * 0.65))
        v_coords = distances / 2.4
        if limb:
            # Keep bark grain in proportion as the girth shrinks. Cap the
            # density at the tip, where the grain is smaller than a pixel.
            girth = tau * (np.asarray(radii[:-1]) + radii[1:]) * 0.5
            period = np.clip(1.35 * girth / repeats, 0.35, 2.4)
            v_coords = np.r_[0.0, np.cumsum(np.diff(distances) / period)]
            slope = np.gradient(radii, distances)
        radial = np.array(
            [
                1
                + rugged
                * (
                    0.63 * cos(3 * tau * k / sides + phase)
                    + 0.37 * sin(5 * tau * k / sides)
                )
                for k in range(sides)
            ]
        )
        verts = []
        norms = []
        uv = []
        faces = []
        tangent = unit(path[1] - path[0])
        ortho = unit(
            np.cross(tangent, UP if abs(tangent[2]) < 0.85 else (1.0, 0.0, 0.0))
        )
        for j, (p, r) in enumerate(zip(path, radii)):
            t = unit(path[min(j + 1, len(path) - 1)] - path[max(0, j - 1)])
            ortho = unit(ortho - t * np.dot(ortho, t))
            b = np.cross(t, ortho)
            for k in range(sides + 1):
                a = tau * k / sides + phase + 0.065 * sin(j * 0.8)
                n = ortho * cos(a) + b * sin(a)
                verts.append(p + r * radial[k % sides] * n)
                norms.append(unit(n - slope[j] * t) if limb else n)
                uv.append((k / sides * repeats, -v_coords[j]))
                if j and k:
                    v = len(verts) - 1
                    u = v - sides - 1
                    faces.extend(((u - 1, u, v), (u - 1, v, v - 1)))
        for k in range(1, sides - 1):
            a = (len(path) - 1) * (sides + 1)
            faces.extend(((0, k + 1, k), (a, a + k, a + k + 1)))
        self.geom(mat, verts, faces, uv, tint, norms)

    def rock(
        self,
        center,
        scale,
        mat="Granite",
        moss=0.0,
        angle=0.0,
        sides=10,
        flat=0.82,
        tint=(1, 1, 1),
    ):
        """Stratified irregular convex stone; moss grows across its upper facets."""
        x, y, z = center
        sx, sy, sz = scale
        theta = (
            np.arange(sides) * tau / sides
            + self.rng.uniform(-0.13, 0.13, sides)
            + angle
        )
        radial = self.rng.uniform(0.78, 1.13, sides)
        rings = []
        for height, width in (
            (-0.06, 0.72),
            (0.20, 1),
            (0.62, 0.94),
            (flat, 0.70),
            (0.99, 0.34),
        ):
            ring = []
            for k, a in enumerate(theta):
                dx = sx * width * radial[k] * cos(a)
                dy = sy * width * radial[k] * sin(a)
                ring.append(
                    (
                        x + dx * cos(angle) - dy * sin(angle) + 0.1 * sx * height,
                        y + dx * sin(angle) + dy * cos(angle),
                        z + sz * (height + self.rng.uniform(-0.045, 0.045)),
                    )
                )
            rings.append(ring)
        weathered = self.name in {
            "lineage_shrine", "stepping_stones", "trail_cairn",
            "mossy_boulder_a", "mossy_boulder_b",
        }
        if weathered:
            # Two additional cut planes per corner. Keeping the original ring
            # centres and seed also keeps stacked stones seated after rebaking.
            rock = np.asarray(rings)
            prev = np.roll(rock, 1, axis=1)
            following = np.roll(rock, -1, axis=1)
            rock = np.stack([
                0.78 * rock + 0.22 * prev,
                0.78 * rock + 0.22 * following,
            ], axis=2).reshape(len(rings), 2 * sides, 3)
            sides *= 2
            rings = []
            for low, high in pairwise(rock):
                rings.extend([low, 0.5 * (low + high)])
            rings.append(rock[-1])
            for j, ring in enumerate(rings[1:-1], 1):
                offset = ring - center
                erosion = 0.038 * np.sin(9 * ring[:, 0] + 6 * ring[:, 1] + 17 * ring[:, 2])
                ring[:, :2] += offset[:, :2] * erosion[:, None]
                ring[:, 2] += sz * 0.011 * np.cos(j + ring[:, 0] * 7)
        top = np.mean(rings[-1], axis=0) + [0, 0, 0.016 * sz]
        surface = mat
        if moss > 0.01 and mat in ("Basalt", "Granite"):
            surface = (
                ("LichenBasalt" if mat == "Basalt" else "LichenGranite")
                if moss > 0.40
                else "RiverShingle"
            )
        shift = self.rng.random()
        verts = []
        tex = []
        faces = []
        for j, ring in enumerate(rings):
            for k in range(sides + 1):
                verts.append(ring[k % sides])
                tex.append((shift + k / sides, 0.97 - j * 0.872 / (len(rings) - 1)))
                if j and k:
                    i = len(verts) - 1
                    o = i - sides - 1
                    faces.extend(((o - 1, o, i), (o - 1, i, i - 1)))
        if weathered:
            # Cavity shade at the soil line and under the next slab.
            shade = np.interp(np.linspace(0, 1, len(rings)), [0, 0.36, 0.8, 1], [0.41, 0.86, 1, 0.93])
            wall_tint = np.repeat(shade, sides + 1)[:, None] * tint
        else:
            wall_tint = tint
        self.geom(surface, verts, faces, tex, wall_tint)
        cap = [*rings[-1], top]
        self.geom(
            "Moss" if moss > 0.48 else mat,
            cap,
            [(k, (k + 1) % sides, sides) for k in range(sides)],
            np.array(cap)[:, :2] * 0.59 + shift,
            tint,
        )
        self.geom(
            mat, rings[0], [(0, k + 1, k) for k in range(1, sides - 1)], color=tint
        )

    def ellipsoid(self, center, radii, mat, color, pear=False, sides=8):
        pts = []
        uv = []
        faces = []
        tints = []
        if self.detail == 2:
            return
        bands = 6 if not self.detail else 3
        sides = sides if not self.detail else 6
        for j in range(bands + 1):
            a = -pi / 2 + 0.012 + (pi - 0.024) * j / bands
            w = cos(a) * (1 - 0.42 * sin(a) if pear else 1)
            for k in range(sides):
                t = k * tau / sides
                groove = (
                    1 - 0.075 * cos(a) ** 2 * (max(0.0, cos(t)) ** 12)
                    if mat == "Peach"
                    else 1.0
                )
                pts.append(
                    np.asarray(center)
                    + radii
                    * np.array([groove * w * cos(t), groove * w * sin(t), sin(a)])
                )
                uv.append((k / sides, j / bands))
                tints.append(
                    np.array(color) * (0.70 + 0.27 * (j / bands) + 0.03 * cos(t))
                )
                if j:
                    p = (j - 1) * sides + k
                    q = (j - 1) * sides + (k + 1) % sides
                    faces.extend(((p, q, q + sides), (p, q + sides, p + sides)))
        faces.extend((0, k + 1, k) for k in range(1, sides - 1))
        faces.extend(
            (bands * sides, bands * sides + k, bands * sides + k + 1)
            for k in range(1, sides - 1)
        )
        self.geom(mat, pts, faces, uv, tints)

    def spray(self, mat, base, axis, across, width, tint=(1, 1, 1), bend=0.14):
        # Curved midrib; two sloping leaf planes prevent a razor-flat edge-on canopy.
        axis = np.asarray(axis)
        base = np.asarray(base)
        right = unit(across)
        self.sprays += 1
        if self.detail:
            if self.sprays % (2 if self.detail == 1 else 4):
                return
            scales = CROWN_LOD_SCALE.get(self.name) if self.role == "Canopy" else None
            # Preserve ground clearance on the lowest drooping boughs.
            if min(base[2], base[2] + axis[2]) < 0.40:
                scales = None
            expansion = (scales or (1.18, 1.42))[self.detail - 1]
            base = base - axis * (expansion - 1) * 0.5
            axis = axis * expansion
            width *= expansion
        mid = base + 0.52 * axis + UP * bend
        pts = [
            base - right * width * 0.46,
            base + right * width * 0.46,
            mid - right * width * 0.55,
            mid + UP * 0.11 * width,
            mid + right * width * 0.55,
            base + axis - right * width * 0.48,
            base + axis + right * width * 0.48,
        ]
        uv = [(0, 1), (1, 1), (0, 0.5), (0.5, 0.5), (1, 0.5), (0, 0), (1, 0)]
        if mat == "river_willow":
            uv = [(u, 1 - v) for u, v in uv]
        faces = [(0, 1, 3), (0, 3, 2), (1, 4, 3), (2, 3, 5), (3, 6, 5), (3, 4, 6)]
        norms = [
            unit(UP * 0.90 + right * (u - 0.5) * 0.74 + unit(axis) * 0.16)
            for u, _ in uv
        ]
        if self.detail:
            subset = [0, 1, 5, 6]
            pts, uv, norms = (
                [values[k] for k in subset] for values in (pts, uv, norms)
            )
            faces = [(0, 1, 3), (0, 3, 2)]
            if scales:
                # Fold broad sprays along the existing diagonal. Keep the centre
                # fixed and leave narrow or nearly parallel twig axes alone.
                span = min(width, np.linalg.norm(axis))
                along = unit(axis)
                normal = np.cross(right, along)
                if span > 0.40 and np.linalg.norm(normal) > 0.48:
                    ridge = unit(normal) * (0.055 * span)
                    pts[0] += ridge
                    pts[3] += ridge
                    pts[1] -= ridge
                    pts[2] -= ridge
                    tilt = (right - along) * 0.08
                    norms[1] = unit(norms[1] + tilt)
                    norms[2] = unit(norms[2] - tilt)
        self.geom(mat, pts, faces, uv, tint, norms)

    def emit(self, asset, materials, lod):
        nodes = []
        for (role, mat), (pos, nrm, uv, color, indices) in self.parts.items():
            if mat not in materials:
                materials[mat] = len(asset.doc["materials"])
                asset.doc["materials"].append(material(asset, mat))

            def yup(values):
                a = np.asarray(values)
                return np.c_[a[:, 0], a[:, 2], -a[:, 1]]

            asset.mesh(
                f"{role}_{mat}_L{lod}",
                {
                    "POSITION": yup(pos),
                    "NORMAL": yup(nrm),
                    "TEXCOORD_0": uv,
                    "COLOR_0": color,
                },
                np.asarray(indices),
                materials[mat],
            )
            nodes.append(len(asset.doc["nodes"]) - 1)
        scene = {"name": f"LOD{lod}", "nodes": nodes}
        if self.fruit_slots:
            scene["extras"] = {"fruitSockets": self.fruit_slots}
        return scene


def material(asset, name):
    leaf = name in SPECIES
    pbr = {"metallicFactor": 0, "roughnessFactor": 0.96}
    mat = {"name": name, "pbrMetallicRoughness": pbr, "doubleSided": True}
    if (
        leaf
        or name in SURFACES
        or name
        in (
            "Heartwood",
            "LichenGranite",
            "LichenBasalt",
            "RiverShingle",
            "Bramble",
            "MagmaCrust",
            "Cinder",
            "HearthFlame",
            "AmberPear",
            "Peach",
            "Fig",
        )
    ):
        blob, mime = tile(name)
        asset.data.extend(bytes(-len(asset.data) % 4))
        view = len(asset.doc["bufferViews"])
        asset.doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(asset.data), "byteLength": len(blob)}
        )
        asset.data.extend(blob)
        imgs = asset.doc.setdefault("images", [])
        tex = asset.doc.setdefault("textures", [])
        tex.append({"source": len(imgs)})
        imgs.append({"bufferView": view, "mimeType": mime})
        pbr["baseColorTexture"] = {"index": len(tex) - 1}
        if leaf:
            mat.update(
                alphaMode="MASK",
                alphaCutoff=0.40,
                emissiveTexture={"index": len(tex) - 1},
                emissiveFactor=[0.13, 0.14, 0.10],
            )
        if name in ("AmberPear", "Fig", "Peach"):
            pbr["roughnessFactor"] = 0.76
        if name == "AmberPear":
            mat["emissiveTexture"] = {"index": len(tex) - 1}
        if name in ("MagmaCrust", "Cinder", "HearthFlame"):
            mat.update(
                emissiveTexture={"index": len(tex) - 1}, emissiveFactor=[1, 0.67, 0.35]
            )
            if name == "HearthFlame":
                mat.update(alphaMode="MASK", alphaCutoff=0.13)
            elif name == "Cinder":
                mat["emissiveFactor"] = [1, 0.44, 0.13]
    if name in ("AmberPear", "LiveCoals", "LavaCore"):
        mat["emissiveFactor"] = {
            "AmberPear": [0.64, 0.24, 0.026],
            "LiveCoals": [0.97, 0.036, 0.001],
            "LavaCore": [1, 0.085, 0.002],
        }[name]
        if name != "AmberPear":
            mat["extensions"] = {
                "KHR_materials_emissive_strength": {"emissiveStrength": 1.7}
            }
            asset.doc["extensionsUsed"] = ["KHR_materials_emissive_strength"]
    return mat


def register(files, surfaces):
    path = (
        ROOT
        / "crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json"
    )
    manifest = json.loads(path.read_text())
    entries = {row["local_path"]: row for row in manifest["entries"]}
    for file in [*files, *sorted(surfaces)]:
        local = file.relative_to(ROOT).as_posix()
        payload = file.read_bytes()
        digest = 0xCBF29CE484222325
        for byte in payload:
            digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        if local in entries:
            entries[local].update(
                digest=f"fnv1a64:{digest:016x}", size_bytes=len(payload)
            )
            continue
        asset_id = "approved-sanctuary-" + file.stem.replace("_", "-")
        entry = {
            "asset_id": asset_id,
            "author": "A-Life sanctuary art",
            "digest": f"fnv1a64:{digest:016x}",
            "external": False,
            "final_art": False,
            "generated": True,
            "generator": {
                "config_path": "scripts/build_sanctuary_pack.py",
                "date": "2026-12-08",
                "seed": file.stem,
                "tool": "authored sanctuary mesh and painted botanical atlas",
            },
            "license": "A-Life-Generated-Source",
            "license_ref": "README.md",
            "local_path": local,
            "placeholder": False,
            "replacement_policy": "regenerate-from-authored-sanctuary-source",
            "size_bytes": len(payload),
            "source": "generated:sanctuary-mesh-and-imagegen-textures",
            "usage_category": "environment-dressing",
        }
        if file in surfaces:
            entry.update(
                asset_id="island-v2-pbr-" + file.stem,
                author="A-Life island art",
                generator={
                    "config_path": "scripts/build_island_pbr.py",
                    "date": "2026-12-13",
                    "seed": file.stem,
                    "tool": "paint, tangent normal and material bake",
                },
                replacement_policy="regenerate-from-authored-island-source",
                source="generated:island-v2-pbr",
            )
        manifest["entries"].append(entry)
        entries[local] = entry
    path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def main():
    import argparse

    from build_island_pbr import finish_model
    from build_sanctuary_props import landmark
    from build_sanctuary_trees import tree

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="*")
    selected = parser.parse_args().assets or [
        *SPECIES,
        "ancient_mother_tree",
        *LANDMARKS,
    ]
    files = []
    surfaces = set()
    for name in selected:
        asset = Asset()
        materials = {}
        scenes = []
        counts = []
        for lod in range(1 if name in LANDMARKS and name != "bramble_thicket" else 3):
            model = Model(
                name, 1347 + sum((i + 1) * ord(c) for i, c in enumerate(name)), lod
            )
            if name in LANDMARKS:
                landmark(model, name)
            else:
                tree(model, name)
            scenes.append(model.emit(asset, materials, lod))
            counts.append(sum(len(part[-1]) for part in model.parts.values()))
        if name == "hearth_pavilion":
            # Warm local illumination also reaches the floor in realtime engines.
            key = "KHR_lights_punctual"
            asset.doc.setdefault("extensionsUsed", []).append(key)
            asset.doc.setdefault("extensions", {})[key] = {
                "lights": [
                    {
                        "name": "Warm stone hearth",
                        "type": "point",
                        "color": [1, 0.31, 0.065],
                        "intensity": 44,
                        "range": 4.5,
                    }
                ]
            }
            scenes[0]["nodes"].append(len(asset.doc["nodes"]))
            asset.doc["nodes"].append(
                {
                    "name": "Hearth_firelight_L0",
                    "translation": [0, 0.76, -2.01],
                    "extensions": {key: {"light": 0}},
                }
            )
        file = OUT / (name + ".glb")
        # Never put the unfinished, embedded-texture model in the live pack.
        # It needs different render pipelines even if the geometry is identical.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / file.name
            asset.write(source, scenes)
            surfaces.update(image.resolve() for image in finish_model(source, file))
        files.append(file)
        print(name, *counts, flush=True)
    register(files, surfaces)


if __name__ == "__main__":
    main()

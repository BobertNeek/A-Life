"""Sculpt the island fauna in metres, in side profile facing -X. One draw per animal."""

import io
from functools import lru_cache
from math import cos, sin, tau
from pathlib import Path

import numpy as np
from PIL import Image

from build_island_prop_catalog import WILDLIFE as NAMES
from build_island_v2_mesh import Asset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates/alife_game_app/assets/creatures/wildlife"
TILES = "cream cinnamon umber scales scutes frog jade coral amber white slate russet paper rose emerald glass".split()
SOLIDS = dict(
    ink="#211c1d",
    ivory="#fae7b7",
    gold="#e5a34a",
    chestnut="#704529",
    moss="#7e873a",
    teal="#318e88",
    charcoal="#423b36",
    pearl="#fff9e1",
    beak="#eab659",
    honey="#eccc63",
    clay="#a46251",
    spruce="#506332",
)


def unit(x):
    a = np.asarray(x, float)
    return a / max(1e-12, np.linalg.norm(a))


@lru_cache(None)
def flight_membranes():
    from scipy import ndimage

    im = Image.open(OUT / "source" / "flight-wings.webp").convert("RGBA")
    alpha = np.asarray(im)[:, :, 3]
    labels, _ = ndimage.label(alpha > 90)
    ids = np.argsort(np.bincount(labels.ravel())[1:])[-4:] + 1
    bounds = []
    for i in ids:
        y, x = np.nonzero(labels == i)
        a = np.asarray(im).copy()
        a[:, :, 3] *= labels == i
        bounds.append(
            (
                y.mean(),
                Image.fromarray(a).crop((x.min(), y.min(), x.max() + 1, y.max() + 1)),
            )
        )
    return [part for _, part in sorted(bounds, key=lambda el: el[0])]


class Animal:
    def __init__(self):
        self.parts = []
        self.rng = np.random.default_rng(83)

    def surface(self, tex, points, faces, uv):
        points, faces = np.array(points), np.array(faces)
        tri = points[faces]
        normals = np.zeros_like(points, dtype=float)
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for k in range(3):
            np.add.at(normals, faces[:, k], cross)
        normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1, keepdims=True))
        self.parts.append((tex, points, normals, np.array(uv), faces))

    def rings(self, tex, path, widths, heights, sides=10, side=(0, 1, 0)):
        path = np.array(path, float)
        pts, uv, faces = [], [], []
        for i, (p, w, h) in enumerate(zip(path, widths, heights)):
            forward = unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)])
            lateral = np.array(side) - forward * np.dot(side, forward)
            if np.linalg.norm(lateral) < 0.005:
                lateral = np.cross(forward, (0, 0, 1))
            lateral = unit(lateral)
            vertical = np.cross(forward, lateral)
            for j in range(sides + 1):
                a = (j / sides - 0.25) * tau
                pts.append(p + w * cos(a) * lateral + h * sin(a) * vertical)
                uv.append((i / (len(path) - 1), j / sides))
                if i and j:
                    n = len(pts) - 1
                    faces.extend(
                        [(n - sides - 2, n - sides - 1, n), (n - sides - 2, n, n - 1)]
                    )
        for j in range(1, sides - 1):
            base = (len(path) - 1) * (sides + 1)
            faces.extend([(0, j + 1, j), (base, base + j, base + j + 1)])
        self.surface(tex, pts, faces, uv)
        _, _, norms, _, _ = self.parts[-1]
        for start in range(0, len(pts), sides + 1):
            norms[start] = norms[start + sides] = unit(
                norms[start] + norms[start + sides]
            )

    def profile(self, tex, sections, n=14):
        # Sections independently shape withers, belly, shoulders and muzzle.
        # Round off the broad nasal and caudal sections before closing the surface.
        # A planar n-gon here pinches the painterly UVs into a conspicuous bullseye.
        def nose(row, sign):
            x, w, b, t = row
            z = (b + t) / 2
            return (
                x + sign * min(w, (t - b) * 0.5) * 0.42,
                0.001,
                z - 0.001,
                z + 0.001,
            )

        sections = [nose(sections[0], -1), *sections, nose(sections[-1], 1)]
        self.rings(
            tex,
            [(x, 0, (bottom + top) / 2) for x, w, bottom, top in sections],
            [w for _, w, _, _ in sections],
            [(top - bottom) / 2 for _, _, bottom, top in sections],
            n,
        )

    def tube(self, tex, path, radii, n=6):
        self.rings(tex, path, radii, radii, n)

    def oval(self, tex, pos, size, n=10, sections=6, slope=0):
        x, y, z = pos
        a, b, c = size
        t = np.linspace(-1.55, 1.55, sections + 1)
        self.rings(
            tex,
            [(x + a * sin(v), y, z + slope * sin(v)) for v in t],
            b * np.cos(t),
            c * np.cos(t),
            n,
        )

    def plate(self, tex, rim, crown, flip=False):
        pts = np.array([crown, *rim], float)
        # UVs use the two strongest principal directions; both mirrored wings get the same paint.
        _, _, axes = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        q = pts @ axes[:2].T
        uv = (q - q.min(0)) / np.maximum(q.max(0) - q.min(0), 1e-6)
        faces = [(0, 1 + i, 1 + (i + 1) % len(rim)) for i in range(len(rim))]
        if (np.cross(pts[1] - pts[0], pts[2] - pts[0])[2] < 0) != flip:
            faces = [(a, c, b) for a, b, c in faces]
        self.surface(tex, pts, faces, uv)

    def eyes(self, x, y, z, r):
        for s in (-1, 1):
            self.oval("ink", (x, s * y, z), (r, 0.70 * r, r * 1.06), 9, 5)
            self.oval(
                "pearl",
                (x - r * 0.29, s * (y + r * 0.56), z + r * 0.35),
                (r * 0.23, r * 0.13, r * 0.23),
                6,
                3,
            )

    def export(self, name):
        tex = list(dict.fromkeys(p[0] for p in self.parts))
        size = 256
        cols = int(np.ceil(np.sqrt(len(tex))))
        rows = (len(tex) + cols - 1) // cols
        atlas = Image.new("RGB", (cols * size, rows * size))
        source = Image.open(OUT / "source" / "fauna-paint.jpg")
        for k, t in enumerate(tex):
            if t.startswith("flight"):
                im = (
                    flight_membranes()[int(t[-1])]
                    .convert("RGB")
                    .resize((size, size), Image.Resampling.LANCZOS)
                )
            elif t == "wasp":
                v, u = np.mgrid[:size, :size] / (size - 1)
                bands = np.cos(18.0 * u + 0.27 * np.cos(6.28 * v))
                f = np.clip((bands + 0.25) * 12, 0, 1)[..., None]
                im = Image.fromarray(
                    np.uint8(
                        np.array([222, 155, 52]) * (1 - f) + np.array([54, 39, 35]) * f
                    )
                )
            elif t == "carapace":
                paint = np.asarray(
                    Image.open(OUT / "source" / "moss-shell.jpg").resize((size, size)),
                    float,
                )
                moss = np.clip(
                    (paint[:, :, 1] / np.maximum(1, paint[:, :, 0]) - 0.66) * 4, 0, 1
                )[..., None]
                im = Image.fromarray(
                    np.uint8(
                        np.clip(paint * (1 - moss * 0.18) + moss * [-12, 23, 5], 0, 255)
                    )
                )
            elif t == "otter_coat":
                w, h = source.size

                def fur(col):
                    return np.asarray(
                        source.crop(
                            (w * col // 4 + 5, 5, w * (col + 1) // 4 - 5, h // 4 - 5)
                        ).resize((size, size)),
                        float,
                    )

                v, u = np.mgrid[:size, :size] / (size - 1)
                chin = np.clip((0.34 - np.minimum(v, 1 - v)) * 8, 0, 1) * np.clip(
                    (0.52 - u) * 6, 0, 1
                )
                mix = chin[..., None] * 0.88
                im = Image.fromarray(np.uint8(fur(1) * (1 - mix) + fur(0) * mix))
            elif t in TILES:
                y, x = divmod(TILES.index(t), 4)
                w, h = source.size
                im = source.crop(
                    (
                        x * w // 4 + 4,
                        y * h // 4 + 4,
                        (x + 1) * w // 4 - 4,
                        (y + 1) * h // 4 - 4,
                    )
                ).resize((size, size), Image.Resampling.LANCZOS)
            else:
                im = Image.new("RGB", (size, size), SOLIDS[t])
            atlas.paste(im, (k % cols * size, k // cols * size))
        pos, nrm, uv, idx = [], [], [], []
        for t, p, n, u, f in self.parts:
            k = tex.index(t)
            # At UV poles several corners share a position. Remove zero-area
            # triangles and their unused seam vertices before serialization.
            triangle = p[f]
            area = np.linalg.norm(
                np.cross(
                    triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]
                ),
                axis=1,
            )
            keep = f[area > 1e-12]
            used, compact = np.unique(keep, return_inverse=True)
            f = compact.reshape(-1, 3)
            p, n, u = p[used], n[used], u[used]
            if not np.allclose(np.linalg.norm(n, axis=1), 1, atol=0.002):
                raise ValueError(f"Invalid normals on {name} {t}")
            idx.extend(f + len(pos))
            pos.extend(p)
            nrm.extend(n)
            uv.extend(((u * 0.96 + 0.02) + [k % cols, k // cols]) / [cols, rows])
        p = np.asarray(pos)
        p[:, 2] -= p[:, 2].min()

        def gl(v):
            return v[:, [0, 2, 1]] * [1, 1, -1]

        a = Asset()
        blob = io.BytesIO()
        atlas.save(blob, format="JPEG", quality=90)
        b = blob.getvalue()
        a.data.extend(b)
        a.doc["bufferViews"].append(dict(buffer=0, byteLength=len(b)))
        a.doc.update(
            images=[dict(bufferView=0, mimeType="image/jpeg")],
            textures=[dict(source=0)],
        )
        a.doc["materials"].append(
            dict(
                name=name + " field colours",
                doubleSided=True,
                pbrMetallicRoughness=dict(
                    baseColorTexture=dict(index=0),
                    metallicFactor=0.12 if name == "dew_beetle" else 0,
                    roughnessFactor=0.35
                    if name in ("dew_beetle", "reed_dragonfly")
                    else 0.83,
                ),
            )
        )
        a.mesh(
            name,
            dict(POSITION=gl(p), NORMAL=gl(np.array(nrm)), TEXCOORD_0=uv),
            np.array(idx),
            0,
        )
        assert len(idx) <= 2500, (name, len(idx))
        a.write(OUT / (name + ".glb"), [dict(nodes=[0], name=name)])
        print(name, len(idx), np.round(p.max(0) - p.min(0), 3), flush=True)


def sided(points, s):
    return [(x, s * y, z) for x, y, z in points]


def bake(name):
    from build_wildlife_invertebrates import invertebrate
    from build_wildlife_vertebrates import vertebrate

    a = Animal()
    if name in (*NAMES[:4], "reed_dragonfly", "wild_wasp_hive"):
        invertebrate(a, name)
    else:
        vertebrate(a, name)
    a.export(name)


if __name__ == "__main__":
    import sys

    for animal in sys.argv[1:] or NAMES:
        bake(animal)

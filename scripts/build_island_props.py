"""Bake individual island food, garden, flora and toy assets in metres."""

import io
from functools import lru_cache
from math import cos, pi, sin, tau
from pathlib import Path

import numpy as np
from build_island_prop_catalog import CARE, FLORA, FOOD, GARDEN, TOYS
from build_sanctuary_pack import UP, Asset, Model, direction, material, unit
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
ISLAND = ROOT / "crates/alife_game_app/assets/landscape/island-v2"
PACK = ISLAND / "props"

CRAFT = [
    "Leather",
    "Madder",
    "Wool",
    "Wicker",
    "Brass",
    "Iron",
    "Parchment",
    "Leaf",
    "Soil",
]
SKINS = {
    "OrchardPear": (230, 158, 46),
    "OrchardFig": (108, 50, 101),
    "OrchardPeach": (246, 177, 80),
    "Melon": (235, 180, 53),
    "Shell": (239, 207, 148),
    "Berry": (178, 32, 47),
    "Root": (222, 119, 46),
    "Spore": (116, 61, 133),
    "Decay": (110, 89, 71),
    "Acorn": (145, 78, 44),
    "Blueberry": (97, 134, 173),
    "Trumpet": (243, 166, 43),
    "Sage": (119, 170, 128),
    "Ivory": (238, 219, 173),
}


SPRAYS = ["SunberryShoot", "SaltSpray", "MossFeathers", "MelonShoot"]


@lru_cache(None)
def swatch(name):
    if name in SPRAYS:
        sheet = Image.open(PACK / "source/botanical-sprays.png").convert("RGBA")
        r, c = divmod(SPRAYS.index(name), 2)
        w, h = sheet.size
        im = sheet.crop(
            (c * w // 2, r * h // 2, (c + 1) * w // 2, (r + 1) * h // 2)
        ).resize((320, 320), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
    if name in CRAFT:
        sheet = Image.open(PACK / "source/handcraft.jpg")
        r, c = divmod(CRAFT.index(name), 3)
        w, h = sheet.size
        im = sheet.crop(
            (c * w // 3 + 5, r * h // 3 + 5, (c + 1) * w // 3 - 5, (r + 1) * h // 3 - 5)
        ).resize((256, 256))
    else:
        rng = np.random.default_rng(sum(map(ord, name)))
        z, x = np.mgrid[0:192, 0:384]
        u, v = x / 384, z / 192
        noise = rng.normal(size=u.shape)
        field = gaussian_filter(noise, 5, mode="wrap")
        field /= field.std()
        rgb = np.broadcast_to(SKINS[name], (*u.shape, 3)).copy().astype(float)
        rgb += (1.6 * field + 3 * noise)[..., None]
        if name in ("OrchardPear", "OrchardFig", "OrchardPeach"):
            if name == "OrchardPeach":
                cheek = (
                    0.5 + 0.5 * np.cos(tau * (u - 0.78) + 0.27 * np.sin(5 * v))
                ) ** 2
                rgb += cheek[..., None] * [-33, -104, -49]
            elif name == "OrchardFig":
                base = np.clip((0.46 - v) * 2.2, 0, 1)
                rgb += base[..., None] * [98, 101, -22]
                rib = (np.cos(tau * 9 * u + 0.65 * v) + 1) * 0.5
                rgb += rib[..., None] * [10, 5, 8]
            else:
                shoulder = (0.5 + 0.5 * np.cos(tau * (u - 0.67))) ** 2
                rgb += shoulder[..., None] * [5, -32, -15]
            d = rng.random(u.shape)
            rgb += (d > 0.977)[..., None] * [37, 27, 17] - (d < 0.018)[..., None] * [
                32,
                29,
                20,
            ]
        if name == "Melon":
            band = np.cos(tau * 10 * u + 0.70 * np.sin(8 * v) + 0.23 * field)
            rgb += np.clip((band - 0.25) * 1.6, 0, 1)[..., None] * [-104, -53, -22]
        if name in ("Shell", "Decay", "Spore"):
            for _ in range({"Shell": 235, "Decay": 68, "Spore": 48}[name]):
                cx, cy = rng.uniform([0, 0], [384, 192])
                rad = rng.uniform(0.65, 3.8) if name == "Shell" else rng.uniform(2, 11)
                dx = (x - cx + 192) % 384 - 192
                d = (dx / rad) ** 2 + ((z - cy) / (rad * 0.79)) ** 2
                hue = {
                    "Shell": [-90, -77, -55],
                    "Decay": [-43, -36, -25],
                    "Spore": [71, 51, 64],
                }[name]
                rgb += np.clip(1.5 - d, 0, 1)[..., None] * hue
        if name == "Root":
            rgb -= np.maximum(0, np.sin(v * 109 + field * 0.32) - 0.8)[..., None] * [
                140,
                106,
                75,
            ]
        if name == "Acorn":
            rgb += (5 * np.cos(91 * u + np.sin(4 * v)) + 3 * np.sin(47 * u))[..., None]
        im = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def prop_material(asset, name):
    if name not in CRAFT and name not in SKINS and name not in SPRAYS:
        m = material(asset, name)
        if name == "AmberGlass":
            m.update(emissiveFactor=[0.94, 0.30, 0.035])
        if name == "Water":
            m["pbrMetallicRoughness"]["roughnessFactor"] = 0.27
        return m
    blob = swatch(name)
    asset.data.extend(bytes(-len(asset.data) % 4))
    view = len(asset.doc["bufferViews"])
    asset.doc["bufferViews"].append(
        {"buffer": 0, "byteOffset": len(asset.data), "byteLength": len(blob)}
    )
    asset.data.extend(blob)
    images = asset.doc.setdefault("images", [])
    textures = asset.doc.setdefault("textures", [])
    idx = len(textures)
    textures.append({"source": len(images)})
    images.append(
        {
            "bufferView": view,
            "mimeType": "image/png" if name in SPRAYS else "image/jpeg",
        }
    )
    m = {
        "name": name,
        "doubleSided": True,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": idx},
            "metallicFactor": 0.55 if name in ("Iron", "Brass") else 0,
            "roughnessFactor": 0.60 if name == "Brass" else 0.89,
        },
    }
    if name in SPRAYS:
        m.update(
            alphaMode="MASK",
            alphaCutoff=0.42,
            emissiveTexture={"index": idx},
            emissiveFactor=[0.11, 0.15, 0.08],
        )
    if name == "Sage":
        m.update(emissiveTexture={"index": idx}, emissiveFactor=[0.06, 0.19, 0.08])
    if name == "OrchardPear":
        m.update(emissiveTexture={"index": idx}, emissiveFactor=[0.42, 0.16, 0.012])
    return m


def shell(
    m,
    center,
    rings,
    mat,
    sides=16,
    color=(1, 1, 1),
    lobes=0,
    depth=0,
    ripple=0,
    stretch=(1, 1),
    sweep=0,
):
    """Turn an ordered cross-section, folding the outer lip for caps and petals."""
    points = []
    uv = []
    faces = []
    for j, (r, z) in enumerate(rings):
        for i in range(sides + 1):
            a = tau * (i % sides) / sides
            radial = r * (1 + depth * cos(lobes * a + 0.26 * j))
            points.append(
                np.array(center)
                + [
                    stretch[0] * radial * cos(a) + sweep * z,
                    stretch[1] * radial * sin(a),
                    z + ripple * r * sin(lobes * a + 0.23 * j),
                ]
            )
            uv.append((i / sides, 1 - j / (len(rings) - 1)))
            if i and j:
                n = len(points) - 1
                k = n - sides - 1
                faces.extend(((k - 1, k, n), (k - 1, n, n - 1)))
    m.geom(mat, points, faces, uv, color)
    for j in (0, len(rings) - 1):
        ring = points[j * (sides + 1) : j * (sides + 1) + sides]
        cap = [(0, i, i + 1) for i in range(1, sides - 1)]
        m.geom(mat, ring, cap if j else [tuple(reversed(t)) for t in cap], color=color)


def oval(m, c, r, mat, tint=(1, 1, 1), sides=12):
    lod = getattr(m, "botanical_lod", 0)
    if lod:
        shell(
            m,
            np.asarray(c) - UP * r[2],
            [
                (r[0] * 0.19, 0),
                (r[0], r[2] * 0.84),
                (r[0] * 0.80, r[2] * 1.52),
                (r[0] * 0.15, r[2] * 2),
            ],
            mat,
            5 if lod == 2 else 7,
            tint,
            stretch=(1, r[1] / r[0]),
        )
    else:
        m.ellipsoid(c, r, mat, tint, sides=sides)


def twig(m, pts, r, mat="Orchard", end=None, sides=6, tint=(1, 1, 1)):
    m.tube(
        pts,
        np.linspace(r, r * 0.55 if end is None else end, len(pts)),
        mat,
        sides,
        tint,
        0.035,
    )


def leaf(m, base, a, length, width, rise, bend, mat="Leaf", tint=(0.82, 0.98, 0.73)):
    d = direction(a)
    right = direction(a + pi / 2)
    base = np.asarray(base)
    if getattr(m, "botanical_lod", 0):
        mid = base + d * length * 0.51 + UP * (rise * 0.51 + bend)
        tip = base + d * length + UP * rise
        m.geom(
            mat,
            [
                base,
                mid - right * width,
                tip,
                mid + right * width,
                mid + UP * width * 0.20,
            ],
            [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
            [(0.5, 1), (0.03, 0.5), (0.5, 0), (0.97, 0.5), (0.5, 0.5)],
            tint,
            [UP] * 5,
        )
        return
    p = [base]
    uv = [(0.5, 1)]
    for t, w in ((0.28, 0.76), (0.60, 1), (0.83, 0.65)):
        mid = base + d * length * t + UP * (rise * t + bend * sin(pi * t))
        for off in (-1, 0, 1):
            p.append(
                mid
                + right * (off * w * width)
                + UP * ((1 - abs(off)) * 0.24 * w * width)
            )
            uv.append((0.5 + 0.47 * off, 1 - t))
    p.append(base + d * length + UP * rise)
    uv.append((0.5, 0))
    f = [(0, 2, 1), (0, 3, 2)]
    for i in (1, 4):
        f.extend(
            [
                (i, i + 1, i + 4),
                (i, i + 4, i + 3),
                (i + 1, i + 2, i + 5),
                (i + 1, i + 5, i + 4),
            ]
        )
    f.extend([(7, 8, 10), (8, 9, 10)])
    # Convex midrib and an upward shading bias keep herbs legible under tree shade.
    normals = [unit(UP + right * (u - 0.5) * 1.3 + d * 0.15) for u, _ in uv]
    m.geom(mat, p, [tuple(reversed(face)) for face in f], uv, tint, normals)


def flower(m, p, size, mat="Petal", tint=(1, 0.78, 0.62), petals=5):
    for i in range(petals):
        leaf(
            m,
            p,
            i * tau / petals,
            size,
            size * 0.33,
            size * 0.22,
            size * 0.18,
            mat,
            tint,
        )
    oval(
        m,
        np.array(p) + [0, 0, size * 0.14],
        (size * 0.25, size * 0.25, size * 0.18),
        "Pollen",
        (0.97, 0.56, 0.075),
        6,
    )


def bake(name):
    from build_island_botanicals import food, vegetation
    from build_island_handcraft import handcraft

    m = Model(name, 8001 + sum(i * ord(s) for i, s in enumerate(name, 1)))
    if name in FOOD:
        food(m, name)
    elif name in FLORA or name in GARDEN:
        vegetation(m, name)
    else:
        handcraft(m, name)
    if name in FOOD or name in (
        "stitched_ball",
        "woven_plush_doll",
        "wooden_bell_wheel",
    ):
        # Rest the tapered root on its flank, then place the lowest point of
        # each loose item exactly at the surface used by the placement pivot.
        angle = -1.59 if name == "sweet_root" else 0
        rotation = np.array(
            [[cos(angle), 0, sin(angle)], [0, 1, 0], [-sin(angle), 0, cos(angle)]]
        )
        for points, normals, _, _, _ in m.parts.values():
            points[:] = np.asarray(points) @ rotation.T
            normals[:] = np.asarray(normals) @ rotation.T
        floor = min(min(point[2] for point in part[0]) for part in m.parts.values())
        for points, _, _, _, _ in m.parts.values():
            points[:] = np.asarray(points) - [0, 0, floor]
    asset = Asset()
    materials = {}
    for _, mat in m.parts:
        if mat not in materials:
            materials[mat] = len(materials)
            asset.doc["materials"].append(prop_material(asset, mat))
    scenes = [m.emit(asset, materials, 0)]
    count = sum(len(p[-1]) for p in m.parts.values())
    if name in FOOD:
        assert count <= 1500, (name, count)
    if name in FLORA:
        for lod in (1, 2):
            smaller = Model(name, 8001 + sum(i * ord(s) for i, s in enumerate(name, 1)))
            smaller.botanical_lod = lod
            vegetation(smaller, name)
            for _, mat in smaller.parts:
                if mat not in materials:
                    materials[mat] = len(materials)
                    asset.doc["materials"].append(prop_material(asset, mat))
            scenes.append(smaller.emit(asset, materials, lod))
    asset.write(PACK / (name + ".glb"), scenes)
    print(name, count, flush=True)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or FOOD + GARDEN + FLORA + TOYS + CARE:
        bake(name)

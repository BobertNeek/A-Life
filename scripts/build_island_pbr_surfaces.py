"""Shared paint and material responses for the island's authored glTF surfaces."""

import os
import zlib
from functools import lru_cache

import numpy as np
from build_island_pbr import ASSETS, ISLAND, PACK
from build_sanctuary_pack import SPECIES
from PIL import Image
from scipy import ndimage as nd

WOOD = {"Timber", "Oak", "Orchard", "Birch", "Thatch"}
STONE = {
    "Granite",
    "Basalt",
    "LichenBasalt",
    "LichenGranite",
    "SaltSpray",
    "RiverShingle",
    "Carving",
}
FIBRE = {"Wicker", "Wool", "Madder", "Parchment", "Leather"}
MOSS = {"Moss", "MossFeathers", "Sage"}
GLOW = {
    "MagmaCrust": 5.4,
    "LavaCore": 5.0,
    "LiveCoals": 3.8,
    "Cinder": 4.1,
    "HearthFlame": 4.3,
    "AmberGlass": 3.4,
    "AmberPear": 0.95,
    "OrchardPear": 0.95,
}
CACHE = {}


@lru_cache(None)
def craft(index, n):
    source = Image.open(ASSETS / ISLAND / "source/pbr-craft-study.jpg").convert("RGB")
    row, col = divmod(index, 2)
    half = source.width // 2
    tile = source.crop(
        (col * half + 3, row * half + 3, (col + 1) * half - 3, (row + 1) * half - 3)
    )
    # Cross-fade paired texels approaching each repeat boundary.

    a = np.asarray(tile.resize((n, n), Image.Resampling.LANCZOS), float)
    b = min(n // 7, 42)
    for axis in (0, 1):
        a = np.swapaxes(a, 0, axis)
        for k in range(b):
            w = 0.5 * (1 - k / b) ** 2
            left = a[k].copy()
            right = a[-1 - k].copy()
            a[k] = left * (1 - w) + right * w
            a[-1 - k] = right * (1 - w) + left * w
        a = np.swapaxes(a, 0, axis)
    return a


def wildlife_tiles(name, n):
    from build_island_wildlife import NAMES, Animal
    from build_wildlife_invertebrates import invertebrate
    from build_wildlife_vertebrates import vertebrate

    a = Animal()
    if name in (*NAMES[:4], "reed_dragonfly", "wild_wasp_hive"):
        invertebrate(a, name)
    else:
        vertebrate(a, name)
    keys = list(dict.fromkeys(part[0] for part in a.parts))
    cols = int(np.ceil(np.sqrt(len(keys))))
    rows = (len(keys) + cols - 1) // cols
    y, x = np.indices((n, n))
    idx = (y * rows // n) * cols + x * cols // n
    rough = np.full((n, n), 0.73)
    metal = np.zeros_like(rough)
    for i, k in enumerate(keys):
        r = 0.72
        if name in ("river_otter", "pond_frog", "tide_crab"):
            r = 0.32
        if name in ("bristle_boar", "meadow_bunny"):
            r = 0.88
        if name == "dew_beetle":
            r = 0.30 if k in ("jade", "amber", "emerald") else 0.38
        if k.startswith("flight") or k == "glass":
            r = 0.39
        if k in ("ink", "pearl"):
            r = 0.22
        if k in ("beak", "ivory"):
            r = 0.53
        if k == "carapace":
            r = 0.78
        rough[idx == i] = r
        if name == "dew_beetle" and k in ("jade", "amber", "emerald"):
            metal[idx == i] = 0.28
    return rough, metal


def write_map(key, channel, a, alpha=None):
    # Use indexed PNG only where measured channel error stays small.
    stem = key.lower().replace("_", "-") + "-" + channel
    ext = "jpg" if channel == "paint" and alpha is None else "png"
    path = PACK / (stem + "." + ext)
    a = np.uint8(np.rint(np.clip(a, 0, 255)))
    if alpha is not None:
        a = np.dstack((a, alpha))
    im = Image.fromarray(a)
    if ext == "jpg":
        im.save(path, quality=91, subsampling=0, optimize=True)
    else:
        if channel in ("normal", "orm"):
            candidate = im.quantize(colors=256, dither=Image.Dither.NONE)
            recovered = np.asarray(candidate.convert("RGB"), dtype=float)
            delta = np.abs(recovered - a.astype(float))
            if np.percentile(delta, 99.9) < (8 if channel == "normal" else 5):
                im = candidate
        im.save(path, optimize=True)
    return path


def surfaces(key, img, wild=False):
    if key in CACHE:
        return CACHE[key]
    n = (
        512
        if (
            wild
            and key
            not in (
                "dew_beetle",
                "meadow_hopper",
                "tide_crab",
                "pond_frog",
                "forest_songbird",
                "reed_dragonfly",
            )
        )
        or key in SPECIES
        or key in ("Thatch", "Timber", "MagmaCrust", "HearthFlame")
        else 256
    )
    # The hollow fills the screen at ground level. Keep its spiral grain at
    # close range without lifting the resolution of the entire island atlas.
    if key == "Heartwood":
        n = 1024
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    alpha = None
    if img is None:
        rgb = np.full((n, n, 3), 215.0)
    else:
        im = img.convert("RGBA").resize((n, n), Image.Resampling.LANCZOS)
        rgba = np.asarray(im)
        rgb = rgba[:, :, :3].astype(float)
        if rgba[:, :, 3].min() < 255:
            alpha = rgba[:, :, 3]
            near = nd.distance_transform_edt(
                alpha < 120, return_distances=False, return_indices=True
            )
            rgb[alpha < 120] = rgb[tuple(near)][alpha < 120]
    if key in WOOD - {"Birch"}:
        study = craft(1 if key == "Thatch" else 0, n)
        weight = {"Thatch": 0.79, "Timber": 0.64, "Oak": 0.27, "Orchard": 0.32}[key]
        if key != "Thatch":
            study = study * (rgb.mean((0, 1)) + 16) / (study.mean((0, 1)) + 16)
        rgb = rgb * (1 - weight) + study * weight
    elif key in STONE - {"Carving"}:
        study = craft(2, n)
        if key not in ("LichenGranite", "LichenBasalt"):
            study = study * (rgb.mean((0, 1)) + 10) / (study.mean((0, 1)) + 10)
        w = 0.52 if key.startswith("Lichen") else 0.30
        rgb = (1 - w) * rgb + w * study
    elif key in FIBRE and key != "Leather":
        study = craft(3, n)
        grain = study.mean(2)
        grain /= max(1, grain.mean())
        rgb *= np.clip(0.70 + 0.30 * grain, 0.74, 1.28)[:, :, None]
    luma = (rgb @ [0.25, 0.61, 0.14]) / 255
    detail = luma - nd.gaussian_filter(luma, 3, mode="wrap")
    broad = luma - nd.gaussian_filter(luma, 16, mode="wrap")
    rgb = np.clip(rgb * (1 + 0.18 * broad[:, :, None]), 0, 255)
    noise = nd.gaussian_filter(rng.normal(size=(n, n)), 0.75, mode="wrap")
    y, _x = np.indices((n, n))
    h = 0.38 * broad + 0.62 * detail + 0.015 * noise
    rough = 0.76
    metal = 0
    gain = 1.7
    if wild:
        rough, metal = wildlife_tiles(key, n)
        if key in ("bristle_boar", "river_otter", "meadow_bunny"):
            h += 0.055 * nd.gaussian_filter(noise, (0.55, 2.7), mode="wrap")
        gain = 1.35
    elif key == "Heartwood":
        # The lining follows a curved UV chart. Let the painted ridges drive
        # relief instead of imposing the straight fibres used for cut timber.
        rough = 0.79
        gain = 2.6
    elif key == "Polypore":
        # The second coordinate follows cap growth from the trunk to the rim.
        rings = np.sin(2 * np.pi * (13 * y / n + 0.14 * np.sin(12 * np.pi * _x / n)))
        h += 0.064 * rings + 0.09 * nd.gaussian_filter(noise, (2.3, 0.48), mode="wrap")
        rough = 0.63 + 0.12 * rings
        gain = 3.2
    elif key in WOOD:
        h += 0.07 * nd.gaussian_filter(noise, (3, 0.55), mode="wrap")
        rough = 0.85 if key == "Thatch" else 0.75
        gain = 3.4
    elif key in STONE:
        green = (
            np.clip((rgb[:, :, 1] - rgb[:, :, 2] - 30) / 43, 0, 1)
            if key.startswith("Lichen")
            else np.clip((rgb[:, :, 1] - 0.88 * rgb[:, :, 0] - 4) / 21, 0, 1)
        )
        rough = 0.555 + 0.36 * green
        gain = 3.1
    elif key in MOSS:
        rough = 0.92
        gain = 2.4
    elif key in FIBRE:
        rough = 0.84 if key == "Leather" else 0.90
        gain = 2.6
        if key != "Leather":
            weave = craft(3, n).mean(2) / 255
            h += 0.45 * (weave - nd.gaussian_filter(weave, 2))
    elif key in ("AmberGlass", "Water"):
        rough = 0.28
        gain = 0.40
    elif key in ("Brass", "Iron"):
        rough = 0.44 if key == "Brass" else 0.67
        metal = 0.78
        gain = 1.3
    elif key in ("Berry", "Blueberry", "Fig", "OrchardFig", "OrchardPear", "AmberPear"):
        rough = 0.32
        gain = 1.2
    elif key in ("Peach", "OrchardPeach"):
        rough = 0.89
        gain = 1.3
    elif key in SPECIES or key == "Leaf":
        rough = 0.74
        gain = 1.0
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2
    normal = np.stack((-gain * dx, gain * dy, np.ones_like(h)), -1)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    rough = np.clip(rough + 0.085 * np.tanh(detail * 4) + 0.015 * noise, 0.18, 0.96)
    ao = np.clip(1 + 0.95 * np.minimum(0, broad + 0.35 * detail), 0.65, 1)
    orm = np.stack((ao, rough, np.broadcast_to(metal, h.shape)), -1)
    maps = {
        "normal": write_map(key, "normal", (normal + 1) * 127.5),
        "orm": write_map(key, "orm", orm * 255),
    }
    if img is not None:
        maps["paint"] = write_map(key, "paint", rgb, alpha)
    if key in GLOW:
        if key in ("MagmaCrust", "Cinder"):
            mask = np.clip(
                (rgb[:, :, 0] - np.maximum(rgb[:, :, 1] * 0.94, rgb[:, :, 2]) - 32)
                / 105,
                0,
                1,
            )
        elif key == "HearthFlame":
            mask = luma * (alpha / 255 if alpha is not None else 1)
        elif key in ("LavaCore", "LiveCoals", "AmberGlass"):
            mask = 0.45 + 0.50 * np.sin(np.pi * (y + 0.5) / n) ** 0.8 + 0.05 * noise
        else:
            mask = np.clip(0.2 + 0.70 * luma + 0.15 * broad, 0, 1)
        if key in ("Cinder", "HearthFlame", "MagmaCrust"):
            mask = np.stack(
                (mask, mask * (0.32 + 0.63 * mask), mask * (0.15 + 0.48 * mask)), -1
            )
        maps["glow"] = write_map(key, "glow", mask * 255)
    CACHE[key] = maps
    return maps


def finish_materials(g, dest, wild):
    doc = g.doc
    images = []
    textures = []
    refs = {}

    def tex(path):
        uri = os.path.relpath(path, dest.parent).replace(os.sep, "/")
        if uri not in refs:
            refs[uri] = len(images)
            textures.append({"source": len(images), "sampler": 0})
            images.append({"uri": uri})
        return {"index": refs[uri]}

    for m in doc["materials"]:
        p = m["pbrMetallicRoughness"]
        key = dest.stem if wild else m["name"]
        color = p.get("baseColorTexture")
        maps = surfaces(key, g.image(color["index"]) if color else None, wild)
        if "paint" in maps:
            p["baseColorTexture"] = tex(maps["paint"])
        p.update(
            metallicFactor=1,
            roughnessFactor=1,
            metallicRoughnessTexture=tex(maps["orm"]),
        )
        m["normalTexture"] = tex(maps["normal"])
        m["occlusionTexture"] = {**tex(maps["orm"]), "strength": 0.80}
        if key in GLOW:
            m["emissiveTexture"] = tex(maps["glow"])
            m["emissiveFactor"] = list(m.get("emissiveFactor", [1, 0.35, 0.045]))
            strength = GLOW[key] * (0.62 if dest.stem == "egg_incubator_cradle" else 1)
            m.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                "emissiveStrength": strength
            }
            used = doc.setdefault("extensionsUsed", [])
            if "KHR_materials_emissive_strength" not in used:
                used.append("KHR_materials_emissive_strength")
        elif key in SPECIES:
            m.pop("emissiveFactor", None)
            m.pop("emissiveTexture", None)
        elif "emissiveTexture" in m:
            m["emissiveTexture"] = tex(maps["paint"])
    g.removed.update(
        im["bufferView"] for im in doc.get("images", []) if "bufferView" in im
    )
    doc.update(
        images=images,
        textures=textures,
        samplers=[
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
        ],
    )

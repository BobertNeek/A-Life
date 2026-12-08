"""Contact-scale sedges, bent grass, clover blossoms and water-worn shingle.

Static terrain dressing for the near chunks. The terrain and its LODs retain
one opaque primitive per chunk. No interactive flora or props are placed here.
"""

import numpy as np
from build_island_v2 import OUT, STEP


def cover(h, water, masks):
    import io

    from build_island_v2_mesh import Asset, linear
    from PIL import Image

    rng = np.random.default_rng(4026)
    patches = {}
    colonies = {}

    def at(grid, x, z):
        u, v = (x + 450) / STEP, (z + 450) / STEP
        c, r = int(u), int(v)
        u, v = u - c, v - r
        a, b, d, e = grid[r, c], grid[r, c + 1], grid[r + 1, c], grid[r + 1, c + 1]
        return (
            a + (b - a) * u + (e - b) * v if u >= v else a + (e - d) * u + (d - a) * v
        )

    def key(x, z):
        return int((x + 450) // 90), int((z + 450) // 90)

    def patch(x, z):
        return patches.setdefault(key(x, z), ([], [], []))

    # Crop to the opaque root of each photographed colony. A small transparent
    # gutter protects the cutout edge at mip transitions.
    atlas = Image.new("RGBA", (1024, 1024))
    sheet = Image.open(OUT / "source/meadow-colonies.png").convert("RGBA")
    for slot in range(4):
        r, c = divmod(slot, 2)
        w, hh = sheet.size
        plant = sheet.crop(
            (c * w // 2, r * hh // 2, (c + 1) * w // 2, (r + 1) * hh // 2)
        )
        bounds = plant.getchannel("A").point(lambda a: 255 if a > 80 else 0).getbbox()
        plant = plant.crop(bounds).resize((504, 504), Image.Resampling.LANCZOS)
        atlas.paste(plant, (c * 512 + 4, r * 512 + 4))

    def plant_bed(x, z, slot, size):
        p, uv, color, f = colonies.setdefault(key(x, z), ([], [], [], []))
        phase = rng.uniform(0, np.pi)
        breadth = size * rng.uniform(0.78, 1.36)
        tall = size * [0.35, 0.18, 0.44, 0.52][slot] * rng.uniform(0.64, 1.15)
        row, col = divmod(slot, 2)
        warmth = rng.uniform(0.74, 1)
        tint = [warmth, min(1, warmth + 0.035), warmth * 0.92]
        for angle in (phase, phase + rng.uniform(1.25, 1.72)):
            dx, dz = 0.5 * breadth * np.cos(angle), 0.5 * breadth * np.sin(angle)
            lo = at(h, x - dx, z - dz) - 0.035
            hi = at(h, x + dx, z + dz) - 0.035
            i = len(p)
            p.extend(
                [
                    (x - dx, lo, z - dz),
                    (x + dx, hi, z + dz),
                    (x + dx + 0.055 * size, hi + tall, z + dz),
                    (x - dx + 0.055 * size, lo + tall, z - dz),
                ]
            )
            uv.extend(
                [
                    ((col + u) / 2, (row + v) / 2)
                    for u, v in [(0, 1), (1, 1), (1, 0), (0, 0)]
                ]
            )
            color.extend([tint] * 4)
            f.extend([(i, i + 1, i + 2), (i, i + 2, i + 3)])

    # Individual cards each carry a many-leaf curved clump. Groups have
    # different dimensions, orientation and species composition; colonies
    # taper to scattered single plants around paths and water edges.
    rr, cc = np.indices(h.shape)
    xx, zz = cc * STEP - 450, rr * STEP - 450
    bank = (masks["river"] < 22) & (zz > 0) & (zz < 296)
    margin = (abs(masks["lake_edge"]) < 7) | (masks["marsh"] < 12)
    dry = (h >= water - 0.10) & (h > 1.1) & (h < 95)
    banks = np.column_stack((xx[bank & dry], zz[bank & dry]))
    margins = np.column_stack((xx[margin & dry], zz[margin & dry]))
    for cluster in range(680):
        choice = rng.random()
        if choice < 0.31:
            x, z = rng.normal([84, 190], [27, 26])
        elif choice < 0.46:
            x, z = rng.normal([62, 216], [12, 10])
        elif choice < 0.69:
            x, z = banks[rng.integers(len(banks))]
        elif choice < 0.82:
            x, z = margins[rng.integers(len(margins))]
        else:
            center = [(-229, -8), (-204, 171), (105, 76), (222, -57)][cluster % 4]
            x, z = rng.normal(center, [29, 21])
        wetland = at(masks["marsh"], x, z) < 15 or at(masks["river"], x, z) < 15
        group = rng.choice(
            [0, 1, 2, 3],
            p=[0.34, 0.14, 0.07, 0.45] if wetland else [0.50, 0.33, 0.16, 0.01],
        )
        axis = rng.uniform(0, 6.28)
        width, length = rng.uniform(0.5, 2.2), rng.uniform(1.4, 5.7)
        for _ in range(rng.integers(17, 27)):
            u, v = rng.normal(size=2) * [width, length]
            px = x + u * np.cos(axis) - v * np.sin(axis)
            pz = z + u * np.sin(axis) + v * np.cos(axis)
            y = at(h, px, pz)
            if (
                y < max(0.8, at(water, px, pz) - 0.06)
                or abs(at(h, px + 0.6, pz) - y) > 0.39
            ):
                continue
            slot = group if rng.random() < 0.8 else rng.choice([0, 1, 2])
            plant_bed(px, pz, slot, rng.uniform(0.52, 1.18))
    # Sub-metre shingle rides the bars in loose downstream bands. Each
    # skirt corner samples the actual triangle under it, including on banks.
    for _ in range(3500):
        x, z = rng.uniform([-240, -102], [229, 347])
        near_river = (
            at(masks["river"], x, z) < 23 and abs(at(h, x, z) - at(water, x, z)) < 2.4
        )
        near_tide = abs(at(masks["inland"], x, z)) < 6 and z > 260
        if not (near_river or near_tide):
            continue
        if at(water, x, z) - at(h, x, z) > 0.40:
            continue
        p, colors, faces = patch(x, z)
        for _ in range(3):
            px, pz = rng.normal((x, z), (0.50, 0.38))
            radius = rng.uniform(0.065, 0.36)
            gray = rng.uniform(76, 149)
            tint = np.array([gray * 1.05, gray, gray * 0.88])
            i = len(p)
            p.append((px, at(h, px, pz) + radius * 0.42, pz))
            colors.append(tint * 1.04)
            for k in range(6):
                a = k * np.pi / 3 + rng.uniform(-0.17, 0.17)
                qx, qz = px + radius * np.cos(a), pz + 0.67 * radius * np.sin(a)
                p.append((qx, at(h, qx, qz) - 0.025, qz))
                colors.append(tint * rng.uniform(0.70, 0.90))
                faces.append((i, i + 1 + (k + 1) % 6, i + 1 + k))

    asset = Asset()
    asset.doc["materials"] = [
        {
            "name": "Meadow blades and alluvial shingle",
            "doubleSided": True,
            "pbrMetallicRoughness": {"roughnessFactor": 0.9, "metallicFactor": 0},
        }
    ]
    buf = io.BytesIO()
    atlas.save(buf, format="PNG")
    blob = buf.getvalue()
    asset.doc["bufferViews"].append(
        {"buffer": 0, "byteOffset": 0, "byteLength": len(blob)}
    )
    asset.data.extend(blob)
    asset.doc.update(
        images=[{"bufferView": 0, "mimeType": "image/png"}], textures=[{"source": 0}]
    )
    asset.doc["materials"].append(
        {
            "name": "Fescue, clover and bankside flowers",
            "alphaMode": "MASK",
            "alphaCutoff": 0.31,
            "doubleSided": True,
            "emissiveTexture": {"index": 0},
            "emissiveFactor": [0.20, 0.23, 0.17],
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "roughnessFactor": 0.96,
                "metallicFactor": 0,
            },
        }
    )
    count = 0
    for (cx, cz), (p, uv, color, f) in sorted(colonies.items()):
        asset.mesh(
            f"Groundcover_{cx}_{cz}_meadow",
            {
                "POSITION": p,
                "TEXCOORD_0": uv,
                "COLOR_0": color,
                "NORMAL": np.tile([0, 1, 0], (len(p), 1)),
            },
            np.array(f),
            1,
        )
        count += len(f)
    for (cx, cz), (v, c, f) in sorted(patches.items()):
        asset.mesh(
            f"Groundcover_{cx}_{cz}_L0",
            {"POSITION": v, "COLOR_0": linear(np.array(c) / 255)},
            np.array(f),
            0,
        )
        count += len(f)
    asset.write(
        OUT / "surface-detail.glb", [{"nodes": list(range(len(asset.doc["nodes"])))}]
    )
    return count

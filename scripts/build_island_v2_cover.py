"""Contact-scale sedges, bent grass, clover blossoms and water-worn shingle.

Static terrain dressing for the near chunks. The terrain and its LODs retain
one opaque primitive per chunk. No interactive flora or props are placed here.
"""

import numpy as np
from build_island_v2 import OUT, STEP


def cover(h, water, masks):
    from build_island_v2_mesh import Asset, linear

    rng = np.random.default_rng(4019)
    patches = {}

    def at(grid, x, z):
        u, v = (x + 450) / STEP, (z + 450) / STEP
        c, r = int(u), int(v)
        u, v = u - c, v - r
        a, b, d, e = grid[r, c], grid[r, c + 1], grid[r + 1, c], grid[r + 1, c + 1]
        return (
            a + (b - a) * u + (e - b) * v if u >= v else a + (e - d) * u + (d - a) * v
        )

    def patch(x, z):
        return patches.setdefault(
            (int((x + 450) // 90), int((z + 450) // 90)), ([], [], [])
        )

    def sprig(x, z, scale, flower):
        p, colors, faces = patch(x, z)
        angle = rng.uniform(0, 6.28)
        floor = at(h, x, z)
        warm = rng.uniform(0, 1)
        foot = np.array([49 + 23 * warm, 81 + 11 * warm, 36])
        tip = np.array([122 + 54 * warm, 161 + 22 * warm, 70 + 12 * warm])
        for k in range(rng.integers(4, 8)):
            t = angle + k * 2.40 + rng.normal(0, 0.23)
            d = np.array([np.cos(t), 0, np.sin(t)])
            sideways = d[[2, 1, 0]] * [-1, 0, 1]
            length = rng.uniform(0.12, 0.39) * scale
            width = rng.uniform(0.007, 0.019) * scale
            root = np.array([x, floor - 0.045, z]) + d * length * 0.16
            middle = root + d * length * 0.34 + [0.03, length * 0.71, 0]
            point = (
                root + d * length * 0.92 + [0.07, length * rng.uniform(0.72, 1.09), 0]
            )
            i = len(p)
            p.extend(
                [
                    root - sideways * width,
                    root + sideways * width,
                    middle - sideways * width * 0.68,
                    middle + sideways * width * 0.68,
                    point,
                ]
            )
            colors.extend([foot, foot, (foot + tip) / 2, tip * 0.89, tip])
            faces.extend(
                [(i, i + 2, i + 1), (i + 1, i + 2, i + 3), (i + 2, i + 4, i + 3)]
            )
        if flower:
            # A small crossed calyx and irregular radial florets, held just
            # above the blades on the bent stem itself.
            base = np.array([x, floor - 0.025, z])
            crown = base + [0.045, 0.33 * scale, 0]
            i = len(p)
            p.extend([base + [-0.009, 0, 0], base + [0.009, 0, 0], crown])
            colors.extend([foot, foot, tip])
            faces.append((i, i + 1, i + 2))
            petal = (
                np.array([231, 207, 125]) if warm > 0.54 else np.array([232, 222, 206])
            )
            for k in range(5):
                t = angle + k * 1.257
                d = np.array([np.cos(t), 0, np.sin(t)]) * 0.052 * scale
                side = np.array([-d[2], 0, d[0]]) * 0.40
                i = len(p)
                p.extend(
                    [
                        crown,
                        crown + d * 0.63 + side,
                        crown + d + [0, 0.014, 0],
                        crown + d * 0.63 - side,
                    ]
                )
                colors.extend([[210, 157, 64], petal, petal, petal])
                faces.extend([(i, i + 2, i + 1), (i, i + 3, i + 2)])

    # Irregular colonies with open soil between. Denser stands hug the
    # lower catchment, with small drifts over the nursery and orchard.
    for _ in range(380):
        choice = rng.random()
        if choice < 0.42:
            x, z = rng.normal([87, 195], [28, 28])
        elif choice < 0.59:
            x, z = rng.normal([63, 215], [13, 13])
        elif choice < 0.76:
            x, z = rng.normal([0, 130], [31, 92])
        else:
            x, z = rng.uniform([-285, -190], [290, 289])
        for _ in range(9):
            px, pz = rng.normal((x, z), (2.6, 2.6))
            if abs(px) > 420 or abs(pz) > 420:
                continue
            ground = at(h, px, pz)
            if ground < max(1.2, at(water, px, pz) + 0.12) or ground > 99:
                continue
            if (
                abs(at(h, px + 0.5, pz) - ground) + abs(at(h, px, pz + 0.5) - ground)
                > 0.34
            ):
                continue
            sprig(px, pz, rng.uniform(0.7, 1.5), rng.random() < 0.14)

    # Sub-metre shingle rides the bars in loose downstream bands. Each
    # skirt corner samples the actual triangle under it, including on banks.
    for _ in range(3500):
        x, z = rng.uniform([-240, -102], [229, 347])
        near_river = 5 < at(masks["river"], x, z) < 13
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
    count = 0
    for (cx, cz), (v, c, f) in sorted(patches.items()):
        asset.mesh(
            f"Groundcover_{cx}_{cz}_L0",
            {"POSITION": v, "COLOR_0": linear(np.array(c) / 255)},
            np.array(f),
            0,
        )
        count += len(f)
    asset.write(OUT / "surface-detail.glb", [{"nodes": list(range(len(patches)))}])
    return count

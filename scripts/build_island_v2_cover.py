"""Contact-scale sedges, bent grass, clover blossoms and water-worn shingle.

Static terrain dressing for the near chunks. The terrain and its LODs retain
one opaque primitive per chunk. No interactive flora or props are placed here.
"""

import numpy as np
from build_island_v2 import OUT, STEP


def cover(h, water, masks):
    from build_island_v2_mesh import Asset, linear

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

    def plant_bed(x, z, slot, size):
        points, normals, colors, faces = colonies.setdefault(
            key(x, z), ([], [], [], [])
        )
        phase = rng.uniform(0, 2 * np.pi)
        # Vary the fan angle, tip twist and arc length of each individual blade.
        # Three curved intervals preserve the bend even in a 55-degree view.
        palettes = [(111, 157, 66), (102, 151, 70), (121, 162, 70), (115, 153, 74)]
        n = rng.integers(5, 9)
        for k in range(n):
            a = phase + k * 2.39996 + rng.uniform(-0.37, 0.37)
            dx, dz = np.cos(a), np.sin(a)
            spread = rng.uniform(0.018, 0.10) * size
            bx, bz = x + dx * spread, z + dz * spread
            base = np.array([bx, at(h, bx, bz) - 0.012, bz])
            tall = rng.uniform(0.108, 0.235) * size * (1.25 if slot == 3 else 1)
            reach = rng.uniform(0.15, 0.31) * size
            width = rng.uniform(0.007, 0.015) * size * (1.32 if slot == 3 else 1)
            turn = rng.uniform(-0.43, 0.43)
            tint = np.array(palettes[slot]) * rng.uniform(0.88, 1.15)
            start = len(points)
            for t, thick in ((0, 0.59), (0.32, 1), (0.63, 0.86), (0.85, 0.49), (1, 0)):
                ang = a + turn * t
                along = np.array([np.cos(ang), 0, np.sin(ang)])
                across = np.array([-np.sin(ang), 0.20 * np.sin(a + t), np.cos(ang)])
                tip = (
                    base
                    + along * reach * (0.48 * t + 0.52 * t * t)
                    + [0, tall * np.sin(t * 2.16), 0]
                )
                for sign in (-1, 1) if thick else (0,):
                    points.append(tip + sign * across * width * thick)
                    norm = np.array([0.12 * dx, 1, 0.12 * dz]) + across * sign * 0.25
                    normals.append(norm / np.linalg.norm(norm))
                    colors.append(tint * (0.78 + 0.37 * t + 0.035 * sign))
            for n0 in (start, start + 2, start + 4):
                faces.extend([(n0, n0 + 1, n0 + 3), (n0, n0 + 3, n0 + 2)])
            faces.append((start + 6, start + 7, start + 8))
            if slot in (1, 2) and k == 0:
                # Distinct rounded leaflets around a common stem joint: the
                # light chevron is part of the leaf, visible from overhead.
                centre = tip
                petals = 3 if slot == 1 else 5
                length = (0.064 if slot == 1 else 0.032) * size
                for j in range(petals):
                    t = a + j * 2 * np.pi / petals
                    outward = np.array([np.cos(t), 0.20, np.sin(t)]) * length
                    side = np.array([-np.sin(t), 0.03, np.cos(t)]) * length
                    local = [
                        (0, 0),
                        (0.39, 0.36),
                        (0.73, 0.54),
                        (0.97, 0.31),
                        (0.88, 0),
                        (0.97, -0.31),
                        (0.73, -0.54),
                        (0.39, -0.36),
                        (0.54, 0),
                    ]
                    i = len(points)
                    for index, (u, v) in enumerate(local):
                        points.append(
                            centre
                            + outward * u
                            + side * v
                            + [0, length * 0.14 * (1 - abs(v)) * np.sin(u * np.pi), 0]
                        )
                        normals.append([0, 1, 0])
                        if slot == 1:
                            colors.append(tint * (1.22 if index in (2, 6, 8) else 0.89))
                        else:
                            colors.append(
                                [230, 180, 68] if index == 0 else [244, 231, 205]
                            )
                    for edge in range(8):
                        tri = (i + 8, i + edge, i + (edge + 1) % 8)
                        # Boundary order is clockwise in XZ, up in game Y.
                        faces.append(tri)

    # Clustered, species-weighted colonies taper into the surrounding terrain.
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
        width, length = rng.uniform(0.18, 0.72), rng.uniform(0.36, 1.64)
        for _ in range(rng.integers(4, 7)):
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
    # Interlocking fescue and clover beds under the sheltering orchard canopy.
    # Neighbouring tufts share small openings and touch at their outer blades.
    for cx, cz in (
        (68, 207),
        (74, 214),
        (78, 193),
        (103, 175),
        (112, 77),
        (-224, 171),
        (-248, -14),
        (227, -61),
        (251, 89),
    ):
        for j in range(62):
            a = rng.uniform(0, 2 * np.pi)
            r = rng.random() ** 0.56
            x = cx + 1.36 * r * np.cos(a)
            z = cz + 0.72 * r * np.sin(a) + 0.19 * np.cos(2.3 * x)
            if at(h, x, z) > max(0.8, at(water, x, z) + 0.04):
                slot = rng.choice([0, 1, 2], p=[0.72, 0.24, 0.04])
                plant_bed(x, z, slot, rng.uniform(0.7, 1.07))
    # Sub-metre shingle rides the bars in loose downstream bands. Each
    # skirt corner samples the actual triangle under it, including on banks.
    # Continue from the approved shoreline bake's first pebble. Grass density
    # and species changes must not move pebbles on the locked river bars.
    rng.bit_generator.state = {
        "bit_generator": "PCG64",
        "state": {
            "state": 304875367755271342517161801763501859864,
            "inc": 334542373039279489639608538865713236279,
        },
        "has_uint32": 1,
        "uinteger": 115870487,
    }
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
    count = 0
    for (cx, cz), (p, normals, color, f) in sorted(colonies.items()):
        asset.mesh(
            f"Groundcover_{cx}_{cz}_meadow",
            {
                "POSITION": p,
                "COLOR_0": linear(np.clip(np.asarray(color) / 255, 0, 1)),
                "NORMAL": normals,
            },
            np.asarray(f),
            0,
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

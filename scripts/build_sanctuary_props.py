"""Nursery joinery, volcanic fracture plates, carved stone and tangled bramble."""

from itertools import pairwise
from math import cos, pi, sin, tau

import numpy as np
from build_island_v2 import FIELD, STEP, N
from build_sanctuary_pack import UP, direction, unit


def beam(m, start, end, width, depth, mat="Timber", tint=(1, 1, 1)):
    s, e = np.array(start), np.array(end)
    t = unit(e - s)
    a = unit(np.cross(t, UP if abs(t[2]) < 0.9 else [0, 1, 0]))
    b = unit(np.cross(t, a))
    ring = [
        a * x * width / 2 + b * y * depth / 2
        for x, y in [
            (-0.75, -1),
            (0.75, -1),
            (1, -0.76),
            (1, 0.76),
            (0.75, 1),
            (-0.75, 1),
            (-1, 0.76),
            (-1, -0.76),
        ]
    ]
    for k, v in enumerate(ring):
        w = ring[(k + 1) % 8]
        m.geom(
            mat,
            [s + v, s + w, e + w, e + v],
            [(0, 1, 2), (0, 2, 3)],
            [
                (0, 0),
                (0.55, 0),
                (0.55, -np.linalg.norm(e - s) / 2.2),
                (0, -np.linalg.norm(e - s) / 2.2),
            ],
            tint,
        )
    # The cut ends need their own planar UVs. Projecting a board lengthwise
    # onto its end used to turn the grain into long vertical streaks.
    end_uv = [(0.51 + v @ a, 0.48 + v @ b) for v in ring]
    faces = [(0, k, k + 1) for k in range(1, 7)]
    for p, cap in ((s, [f[::-1] for f in faces]), (e, faces)):
        m.geom(mat, [p + r for r in ring], cap, end_uv, np.asarray(tint) * 0.78)


def split_log(m, start, end, radius, phase):
    """Burnt billet with a split face, furrowed bark and chipped ends."""
    p, q = np.array(start), np.array(end)
    axis = unit(q - p)
    across = unit(np.cross(UP, axis))
    up = np.cross(axis, across)
    # Cut the bottom flat and open two checks down the length of the wood.
    profile = [
        (0.88, -0.52), (1.0, -0.13), (0.94, 0.27), (0.82, 0.46),
        (0.55, 0.41), (0.72, 0.60), (0.54, 0.83), (0.14, 0.96),
        (-0.24, 0.99), (-0.42, 0.84), (-0.36, 0.56), (-0.53, 0.81),
        (-0.78, 0.60), (-0.97, 0.21), (-0.94, -0.32), (-0.84, -0.52),
    ]
    rings = []
    # The char is the same fissured material as the coal bed. Stretch
    # the grain along the log, and give the end grain its own projection.
    for t, scale in [(0., 0.78), (0.048, 1.), (0.38, 1.03), (0.79, 0.9), (0.96, 0.91), (1., 0.69)]:
        ring = []
        for k, (x, y) in enumerate(profile):
            wave = phase + k * 2.47 + t * 5.7
            split = (0.012 if t in (0., 1.) else 0.005) * sin(wave)
            local = across * (x + 0.045 * sin(phase + 7 * t)) + up * y
            ring.append(p + (q - p) * t + axis * split + local * radius * scale * (1 + 0.065 * cos(wave)))
        rings.append((t, ring))
    count = len(profile)
    for (t0, a), (t1, b) in pairwise(rings):
        for i in range(count):
            j = (i + 1) % count
            u = phase + i * 0.13
            shade = 0.35 if i in (3, 4, 9, 10) else 0.87 + 0.12 * cos(i * 3 + phase)
            m.geom(
                "Cinder", [a[i], a[j], b[j], b[i]], [(0, 1, 2), (0, 2, 3)],
                [(u, t0), (u + 0.13, t0), (u + 0.13, t1), (u, t1)],
                np.array((0.94, 0.82, 0.73)) * shade,
            )
    for t, ring in (rings[0], rings[-1]):
        center = p + t * (q - p)
        uv = [(0.27 + 0.23*x, 0.25 + 0.23*y) for x, y in [(0, 0), *profile]]
        cap = [(0, k + 1, (k + 1) % count + 1) for k in range(count)]
        m.geom("Cinder", [center, *ring], cap if t else [f[::-1] for f in cap], uv)


def firebrick(m, outline, front, back, seed, tint, material="Granite"):
    """A dressed stone with a chipped arris and a dark mortar joint."""
    # Points run counterclockwise in the X/Z elevation, facing the room.
    shape = np.array(outline)
    center = shape.mean(axis=0)
    face = []
    for i, point in enumerate(shape):
        for neighbour in (shape[i - 1], shape[(i + 1) % 4]):
            face.append(point + (neighbour - point) * (0.043 + 0.028 * sin(seed + i * 2.9)))
    shoulder = np.array(face)
    inset = center + (shoulder - center) * 0.88
    uv = np.array((0.31, 0.57)) * seed
    edge = [(x, front + 0.017, z) for x, z in shoulder]
    top = [(x, front + 0.004 * sin(i + seed), z) for i, (x, z) in enumerate(inset)]
    bottom = [(x, back, z) for x, z in shoulder]
    base = np.asarray(tint) * (0.9 + 0.1 * cos(1.2 * seed))
    m.geom(material, top, [(0, k, k + 1) for k in range(1, 7)], inset * 1.6 + uv, base)
    m.geom(
        material, bottom, [(0, k + 1, k) for k in range(1, 7)],
        shoulder * 1.6 + uv, base * 0.52,
    )
    for i in range(8):
        j = (i + 1) % 8
        span = np.linalg.norm(shoulder[i] - shoulder[j])
        for near, far, depth, shade in (
            (top, edge, 0.025, 1.12),
            (edge, bottom, back - front, 0.68),
        ):
            m.geom(
                material,
                [near[j], near[i], far[i], far[j]],
                [(0, 1, 2), (0, 2, 3)],
                uv + np.array([(span, 0), (0, 0), (0, depth), (span, depth)]) * 1.6,
                base * shade,
            )


def hearth(m):
    m.role = "Hearth"
    for side in (-1, 1):
        m.rock((side * 0.91, 2.25, 0.02), (0.44, 0.58, 0.73), "Basalt", 0.02, sides=8)
        m.rock((side * 0.88, 2.36, 0.60), (0.40, 0.48, 0.76), "Granite", 0.03, sides=7)
    m.rock((0, 2.85, 0.02), (1.25, 0.42, 1.22), "Basalt", 0.02, sides=11)
    m.rock((0, 2.42, 1.23), (1.38, 0.61, 0.48), "Granite", 0.10, sides=8)
    for j in range(10):
        z = 1.57 + j * 0.51
        m.rock(
            (0.37 + 0.11 * sin(j * 0.66), 2.83, z),
            (0.70 - 0.025 * j, 0.50 - 0.010 * j, 0.63),
            "Basalt",
            0.05,
            sides=8,
        )
    # Recess the lining behind the logs. Stagger the joints and grade the
    # colour from ash at the base to soot beneath the throat of the flue.
    for row in range(5):
        z = 0.24 + row * 0.213
        edges = [-0.79, -0.41, 0.04, 0.38, 0.79] if row % 2 else [-0.79, -0.22, 0.24, 0.79]
        for index, (left, right) in enumerate(pairwise(edges)):
            key = 11 + 4 * row + index
            high = z + 0.204
            right -= 0.01
            firebrick(
                m,
                [(left, z), (right, z), (right, high), (left, high)],
                2.373 + 0.014 * sin(key),
                2.64,
                key,
                np.array((0.77, 0.55, 0.42)) * (1 - 0.13 * row),
                "Basalt",
            )
    # Deep, individually seated arch stones surround the opening. The
    # central keystone projects forward beyond the rest of the arch.
    for j in range(9):
        a, b = j * pi / 9 + 0.008, (j + 1) * pi / 9 - 0.008
        inner, outer = (0.60, 1.015) if j == 4 else (0.645, 0.925)
        q = [
            (r * cos(t), 0.62 + r * sin(t))
            for t, r in ((a, inner), (a, outer), (b, outer), (b, inner))
        ]
        face = 1.696 if j == 4 else 1.762 + 0.018 * cos(3.7 * j)
        firebrick(m, q, face, 2.32, j, (0.82, 0.71, 0.59))
    for k in range(6):
        a = k * tau / 6
        m.rock(
            (0.36 + 0.40 * cos(a), 2.83 + 0.29 * sin(a), 6.57),
            (0.25, 0.20, 0.24),
            "Basalt",
            sides=7,
        )
    for k in range(12):
        a = k * tau / 12
        m.rock(
            (cos(a) * 0.72, 2.13 + sin(a) * 0.48, 0.02),
            (0.25, 0.20, 0.23),
            "Basalt",
            sides=7,
        )
    split_log(m, (-0.48, 1.83, 0.204), (0.45, 2.44, 0.22), 0.115, 0.39)
    split_log(m, (-0.53, 2.29, 0.22), (-0.05, 2.52, 0.206), 0.115, 0.61)
    split_log(m, (0.51, 1.84, 0.285), (-0.46, 2.40, 0.416), 0.096, 0.17)
    for j in range(25):
        x, y = m.rng.normal((0, 2.13), (0.31, 0.16))
        m.rock(
            (x, y, 0.14 + m.rng.uniform(0.01, 0.11)),
            (0.17, 0.12, 0.12),
            "Cinder" if j % 4 else "Basalt",
            sides=7,
            tint=(0.94, 0.78, 0.63),
        )
    for a, span, high in [(0, 1.08, 0.70), (1.47, 0.63, 0.45)]:
        p = np.array([0, 2.13, 0.21])
        v = direction(a) * span * 0.5
        m.geom(
            "HearthFlame",
            [p - v, p + v, p + v + UP * high, p - v + UP * high],
            [(0, 1, 2), (0, 2, 3)],
            [(0, 1), (1, 1), (1, 0), (0, 0)],
        )


def trestle(m, x):
    # Two uneven planks, each pinned through the saddle of the trestle.
    # Keep the seat edges, height and passage clearances of the old bench.
    oak = (0.69, 0.53, 0.39)
    heartwood = (0.44, 0.32, 0.23)
    for side in (-1, 1):
        px = x + side * 0.141
        beam(
            m,
            (px, -0.84, 0.531),
            (px, 1.72 + side * 0.015, 0.532),
            0.267,
            0.111,
            tint=(1, 0.91, 0.78) if side == 1 else (0.83, 0.74, 0.64),
        )
    beam(m, (x, -0.71, 0.194), (x, 1.49, 0.194), 0.092, 0.111, tint=heartwood)
    for y in (-0.58, 1.36):
        beam(m, (x - 0.265, y, 0.434), (x + 0.265, y, 0.434), 0.18, 0.101, tint=oak)
        for side in (-1, 1):
            foot = x + side * 0.205
            beam(
                m, (foot, y, -0.01), (x + side * 0.115, y, 0.435), 0.14, 0.121, tint=oak
            )
            px = x + side * 0.141
            beam(m, (px, y, 0.55), (px, y, 0.591), 0.036, 0.036, tint=heartwood)
        beam(m, (x - 0.236, y, 0.197), (x + 0.236, y, 0.197), 0.139, 0.091, tint=oak)
        beam(
            m,
            (x, y - 0.104, 0.196),
            (x, y + 0.104, 0.196),
            0.064,
            0.068,
            tint=heartwood,
        )


def pavilion(m):
    m.role = "Frame"
    for x in (-3.45, 3.45):
        for y in (-2.84, 2.84):
            m.rock((x, y, 0), (0.56, 0.50, 0.36), "Granite", 0.22, sides=9)
            beam(m, (x, y, 0.21), (x + 0.06 * np.sign(x), y, 3.19), 0.38, 0.39)
            for height, width, thick in (
                (0.36, 0.48, 0.19),
                (0.49, 0.43, 0.047),
                (2.69, 0.43, 0.055),
                (2.82, 0.49, 0.16),
                (2.95, 0.56, 0.082),
            ):
                cx = x + 0.06 * np.sign(x) * (height - 0.21) / 2.98
                beam(
                    m,
                    (cx, y, height - thick / 2),
                    (cx, y, height + thick / 2),
                    width,
                    width,
                    tint=(0.62, 0.46, 0.32),
                )
            for dx, dy in ((-np.sign(x), 0), (0, -np.sign(y))):
                m.tube(
                    [
                        (x, y, 2.14),
                        (x + dx * 0.32, y + dy * 0.32, 2.65),
                        (x + dx * 1.06, y + dy * 1.06, 3.12),
                    ],
                    [0.13, 0.16, 0.11],
                    "Orchard",
                    7,
                )
    for y in (-2.84, 2.84):
        beam(m, (-3.67, y, 3.09), (3.67, y, 3.09), 0.32, 0.27)
        for x in (-3.45, 0, 3.45):
            beam(m, (x, y, 3.10), (x * 0.53, 0, 5.38), 0.19, 0.19)
    for x in (-3.45, 3.45):
        beam(m, (x, -2.98, 3.12), (x, 2.98, 3.12), 0.32, 0.28)
    beam(m, (-2.38, 0, 5.34), (2.38, 0, 5.36), 0.33, 0.34)
    # Pegged bench seats sit against the two sides, outside the open floor.
    for x in (-3.12, 3.12):
        trestle(m, x)
    m.role = "Thatched_roof"
    # Four hip planes meet on a short ridge. Scalloped overlapping eaves carry
    # separate straw ends and visible bundle ties at the ridge.
    eaves = [(-4.12, -3.55), (4.12, -3.55), (4.12, 3.55), (-4.12, 3.55)]
    ridge = [(-2.14, 0), (2.14, 0), (2.14, 0), (-2.14, 0)]
    rng = m.rng
    for face in range(4):
        nxt = (face + 1) % 4
        a, b = np.array(eaves[face]), np.array(eaves[nxt])
        c, d = np.array(ridge[face]), np.array(ridge[nxt])
        panels = 32 if face % 2 == 0 else 25
        ends = []
        for k in range(panels + 1):
            t = k / panels
            e = a * (1 - t) + b * t
            top = c * (1 - t) + d * t
            out = unit(e - top)
            # Close the hips exactly and keep structural timbers under the eaves.
            e += out * sin(pi * t) * (0.06 * cos(7 * t) + 0.075 * sin(29 * t))
            low = (
                3.19
                + 0.10 * (2 * t - 1) ** 2
                + 0.055 * sin(pi * t) * sin(19 * t + face)
            )
            ends.append((e, top, low))
        for k in range(panels):
            pair = ends[k : k + 2]
            for tier in range(4):
                f = tier / 4
                g = (tier + 1) / 4

                def roofpoint(sample, fraction, edge):
                    e, top, low = sample
                    xy = e * (1 - fraction) + top * fraction
                    z = low + (5.71 - low) * fraction - 0.29 * sin(pi * fraction)
                    if edge and fraction > 0:
                        xy += unit(e - top) * 0.135
                        z -= 0.021
                    return [*xy, z]

                q = [
                    roofpoint(pair[0], f, True),
                    roofpoint(pair[1], f, True),
                    roofpoint(pair[1], g, False),
                    roofpoint(pair[0], g, False),
                ]
                u0 = k / panels * 5
                u1 = (k + 1) / panels * 5
                uv = [(u0, 1.48), (u1, 1.48), (u1, 0.0), (u0, 0)]
                faces = [(0, 1, 2), (0, 2, 3)]
                if tier == 3 and face % 2:
                    # A hip terminates in one point at the end of the ridge.
                    q = q[:3]
                    uv = uv[:3]
                    faces = [(0, 1, 2)]
                # Stagger the straw courses and expose the darker cut underside.
                stain = 0.93 + 0.07 * sin(1.7 * k + tier * 3.4)
                m.geom(
                    "Thatch",
                    q,
                    faces,
                    np.asarray(uv) + (tier * 0.43, 0),
                    np.array((0.90, 0.79, 0.65)) * stain,
                )
                if tier:
                    a0, a1 = np.asarray(q[:2])
                    m.geom(
                        "Thatch",
                        [a0, a1, a1 - UP * 0.073, a0 - UP * 0.073],
                        [(0, 1, 2), (0, 2, 3)],
                        [(u0, 0), (u1, 0), (u1, 0.16), (u0, 0.16)],
                        (0.39, 0.29, 0.18),
                    )
                if tier == 0:
                    p0, p1 = np.array(q[0]), np.array(q[1])
                    m.geom(
                        "Thatch",
                        [p0, p1, p1 - UP * 0.24, p0 - UP * 0.24],
                        [(0, 1, 2), (0, 2, 3)],
                        [(u0, 0.5), (u1, 0.5), (u1, 0.92), (u0, 0.92)],
                        (0.68, 0.57, 0.46),
                    )
                    for _ in range(3):
                        t = rng.random()
                        pos = p0 * (1 - t) + p1 * t
                        dr = np.r_[unit(pair[0][0] - pair[0][1]), 0.0]
                        m.tube(
                            [
                                pos - dr * 0.25 + UP * 0.11,
                                pos + dr * 0.02 - UP * 0.10,
                                pos + dr * 0.06 - UP * rng.uniform(0.18, 0.34),
                            ],
                            [0.016, 0.013, 0.006],
                            "Thatch",
                            4,
                        )
    m.tube(
        [
            (-2.53, 0, 5.62),
            (-2.13, 0, 5.77),
            (0.13, 0, 5.80),
            (2.12, 0.01, 5.76),
            (2.50, 0, 5.62),
        ],
        [0.07, 0.23, 0.25, 0.23, 0.07],
        "Thatch",
        10,
    )
    for x in np.arange(-2.08, 2.22, 0.48):
        m.tube(
            [
                (x, -0.28, 5.60),
                (x, -0.20, 5.91),
                (x, 0, 6.01),
                (x, 0.21, 5.90),
                (x, 0.28, 5.59),
            ],
            [0.03] * 5,
            "Orchard",
            5,
        )
    hearth(m)


def terrain_height(x, z):
    grid = np.frombuffer(FIELD.read_bytes()[32:], "<f4").reshape(N, N)
    u, v = (x + 450) / STEP, (z + 450) / STEP
    i, j = int(u), int(v)
    u -= i
    v -= j
    return (
        (1 - max(u, v)) * grid[j, i]
        + min(u, v) * grid[j + 1, i + 1]
        + max(u - v, 0) * grid[j, i + 1]
        + max(v - u, 0) * grid[j + 1, i]
    )


def bridge(m):
    pivot = terrain_height(15, 130)

    def ground(x, y):
        return terrain_height(15 + x, 130 - y) - pivot

    def deck(x, y):
        t = (x + 11) / 22
        return (1 - t) * ground(-11, y) + t * ground(11, y) + 0.055 + 2.78 * t * (1 - t)

    m.role = "Walkable_deck"
    for k in range(55):
        left = -11 + k * 0.4
        right = left + 0.4
        w = m.rng.uniform(1.15, 1.23)
        q = np.array(
            [
                (x, y, deck(x, y))
                for x, y in ((left, -w), (right, -w), (right, w), (left, w))
            ]
        )
        v = m.rng.uniform(0.62, 0.98)
        m.geom(
            "Timber",
            q,
            [(0, 1, 2), (0, 2, 3)],
            [(0, 0.06), (0.28, 0.06), (0.28, 1.1), (0, 1.1)],
            (v, v * 0.92, v * 0.79),
        )
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            m.geom(
                "Timber",
                [q[a], q[b], q[b] - UP * 0.145, q[a] - UP * 0.145],
                [(0, 1, 2), (0, 2, 3)],
                color=(0.67, 0.61, 0.51),
            )
    m.role = "Bridge_frame"
    for side in (-1, 1):
        y = 0.98 * side
        xx = np.linspace(-10.8, 10.8, 10)
        for a, b in pairwise(xx):
            beam(m, (a, y, deck(a, y) - 0.29), (b, y, deck(b, y) - 0.29), 0.28, 0.34)
        for x in (-9.4, -5.2, -1.7, 1.7, 5.2, 9.4):
            base = ground(x, y) - 0.11 if abs(x) in (5.2, 9.4) else deck(x, y) - 0.50
            stop = deck(x, y) + 0.79
            m.tube(
                [(x, y, base), (x, y, deck(x, y) + 0.02), (x + 0.046, y * 1.04, stop)],
                [0.18, 0.135, 0.124],
                "Oak",
                8,
            )
            if abs(x) in (5.2, 9.4):
                m.rock(
                    (x, y, ground(x, y) - 0.13),
                    (0.39, 0.37, 0.43),
                    "Granite",
                    0.28,
                    sides=8,
                )
        for a, b in zip([-9.4, -5.2, -1.7, 1.7, 5.2], [-5.2, -1.7, 1.7, 5.2, 9.4]):
            z = deck(a, y) + 0.69
            m.tube(
                [
                    (a, y, z),
                    ((a + b) / 2, y + 0.035 * side, deck((a + b) / 2, y) + 0.62),
                    (b, y, deck(b, y) + 0.68),
                ],
                [0.083, 0.074, 0.081],
                "Orchard",
                7,
            )
        for x in (-5.2, 5.2):
            for sign in (-1, 1):
                beam(
                    m,
                    (x, y, deck(x, y) - 1.42),
                    (x + 1.39 * sign, y, deck(x + 1.39 * sign, y) - 0.31),
                    0.15,
                    0.18,
                )
    for x in (-5.2, 5.2):
        beam(m, (x, -1.27, deck(x, 0) - 0.62), (x, 1.27, deck(x, 0) - 0.62), 0.27, 0.26)


def shrine(m):
    m.role = "Carved_gate"
    for side in (-1, 1):
        for j in range(3):
            m.rock(
                (side * 1.61, 0, j * 0.54),
                (0.72 - 0.06 * j, 0.74 - 0.06 * j, 0.65),
                "Granite",
                0.57 if j == 0 else 0.15,
                sides=9,
            )
    # Individual voussoirs taper inwards and seat on the springing stones.
    for j in range(11):
        a0 = j * pi / 11 + 0.004
        a1 = (j + 1) * pi / 11 - 0.004
        pts = []
        for y in (-0.47, 0.46):
            for a, r in ((a0, 1.25), (a0, 1.96), (a1, 1.96), (a1, 1.25)):
                pts.append(
                    [
                        r * cos(a),
                        y,
                        1.52 + r * sin(a) + (0.12 if j == 5 and r > 1.8 else 0),
                    ]
                )
        # Keep the spring line, opening and outer silhouette. Recess the two
        # faces slightly into a weathered chamfer rather than a razor edge.
        front = np.array(pts[:4])
        back = np.array(pts[4:])
        center = (front + back) * 0.5
        grain = 0.94 + 0.06 * cos(2.4 * j)
        layers = []
        for face, inset, offset in (
            (front, 0.14, 0.0),
            (front, 0.035, 0.025),
            (front, 0.0, 0.055),
            (back, 0.0, 0.055),
            (back, 0.035, 0.025),
            (back, 0.14, 0.0),
        ):
            ring = face + (face.mean(axis=0) - face) * inset
            ring[:, 1] += np.sign(center[:, 1] - face[:, 1]) * offset
            layers.append(ring)

        def panel(q, material, shade):
            m.geom(
                material,
                q,
                [(0, 1, 2), (0, 2, 3)],
                np.c_[q[:, 0] + q[:, 1] * 0.67, -q[:, 2] + q[:, 1] * 0.66],
                np.array((0.82, 0.88, 0.83)) * grain * shade,
            )

        panel(layers[0], "Granite", 1.0)
        panel(layers[-1][::-1], "Granite", 1.0)
        for band, (near, far) in enumerate(pairwise(layers)):
            for k in range(4):
                nxt = (k + 1) % 4
                material = "Moss" if k == 1 and j % 4 else "Granite"
                shade = 0.66 if k in (0, 2) and band == 2 else 1.0
                panel(np.array([near[k], far[k], far[nxt], near[nxt]]), material, shade)

    # Low-relief genealogical tree on the weathered keystone, with branching vines at the feet.
    def relief(line, r):
        m.tube(
            [(x, -0.492, z) for x, z in line],
            np.linspace(r, 0.013, len(line)),
            "Carving",
            6,
            (0.38, 0.30, 0.18),
        )

    relief([(0, 2.84), (-0.04, 3.04), (0.02, 3.26), (0.0, 3.43)], 0.047)
    for side in (-1, 1):
        relief([(-0.01, 3.03), (side * 0.12, 3.10), (side * 0.17, 3.21)], 0.034)
        relief([(0, 3.21), (side * 0.09, 3.27), (side * 0.12, 3.35)], 0.026)
        vine = [
            (side * 1.84, -0.48, 0.12),
            (side * 1.57, -0.53, 0.52),
            (side * 1.72, -0.49, 1.0),
            (side * 1.61, -0.49, 1.43),
            (side * 1.45, -0.49, 1.98),
        ]
        m.tube(vine, [0.058, 0.047, 0.04, 0.028, 0.01], "Orchard", 6)
        for k in range(8):
            p = np.array(vine[k // 2]) + [0.13 * (k % 2), -0.03, 0.12 * (k % 2)]
            m.spray(
                "hearth_oak",
                p,
                [side * 0.22, -0.03, 0.29],
                (0.80, 0.21, 0.17),
                0.30,
                (0.72, 0.86, 0.63),
                0.02,
            )


def emberstone(m):
    rng = m.rng
    outline = np.array(
        [
            (
                1.38 * cos(k * tau / 11) * rng.uniform(0.85, 1.10),
                1.00 * sin(k * tau / 11) * rng.uniform(0.91, 1.08),
            )
            for k in range(11)
        ]
    )
    sites = np.array(
        [
            (-0.95, -0.22),
            (-0.75, 0.54),
            (-0.56, -0.66),
            (-0.35, 0.04),
            (-0.08, 0.70),
            (0.16, -0.64),
            (0.27, 0.03),
            (0.60, 0.54),
            (0.93, -0.34),
            (1.15, 0.25),
        ]
    )

    def elevation(p):
        x, y = p
        return (
            0.37
            + 1.10 * max(0, 1 - (x / 1.53) ** 2 - (y / 1.16) ** 2) ** 0.72
            + 0.20 * x
            + 0.09 * y
        )

    m.role = "Split_basalt"
    side_cracks = set()
    for j, site in enumerate(sites):
        poly = outline.copy()
        for other in sites:
            normal = other - site
            if np.linalg.norm(normal) < 0.01:
                continue
            dist = (poly - (other + site) / 2) @ normal
            clipped = []
            for i, p in enumerate(poly):
                q = poly[(i + 1) % len(poly)]
                dp, dq = dist[i], dist[(i + 1) % len(poly)]
                if dp <= 0:
                    clipped.append(p)
                if (dp <= 0) != (dq <= 0):
                    clipped.append(p + (q - p) * dp / (dp - dq))
            poly = np.array(clipped)
        center = poly.mean(0)
        n = len(poly)
        gaps = 0.90 if j % 3 else 0.86
        ring = center + (poly - center) * gaps
        height = rng.uniform(-0.08, 0.09)
        top = np.array([[*p, elevation(p) + height] for p in ring])
        peak = [*center, elevation(center) + 0.10 + height]
        m.geom(
            "MagmaCrust",
            [*top, peak],
            [(i, (i + 1) % n, n) for i in range(n)],
            color=(0.75, 0.68, 0.68),
        )
        for i in range(n):
            k = (i + 1) % n
            a, b = top[i], top[k]
            low0 = np.r_[ring[i] * 0.91, 0.01]
            low1 = np.r_[ring[k] * 0.91, 0.01]
            m.geom(
                "MagmaCrust",
                [low0, low1, b, a],
                [(0, 1, 2), (0, 2, 3)],
                [(0, 1), (0.7, 1), (0.7, 0), (0, 0)],
                (0.58, 0.54, 0.56),
            )
            # The shared original polygon boundary carries recessed orange rock.
            p, q = poly[i], poly[k]
            # Only internal faults glow. The exposed outer silhouette is basalt.
            if not any(
                np.linalg.norm(other - site) > 0.01
                and abs((p - (other + site) / 2) @ (other - site)) < 1e-6
                and abs((q - (other + site) / 2) @ (other - site)) < 1e-6
                for other in sites
            ):
                continue
            u, v = np.r_[p, elevation(p) - 0.091], np.r_[q, elevation(q) - 0.091]
            m.geom(
                "LavaCore",
                [a - UP * 0.095, b - UP * 0.095, v, u],
                [(0, 1, 2), (0, 2, 3)],
                color=(0.96, 0.33, 0.025),
            )
            for t, point in ((0, p), (1, q)):
                key = tuple(np.round(point, 5))
                edge_vector = np.roll(outline, -1, axis=0) - outline
                offset = point - outline
                if key not in side_cracks and np.any(
                    abs(
                        edge_vector[:, 0] * offset[:, 1]
                        - edge_vector[:, 1] * offset[:, 0]
                    )
                    < 1e-5
                ):
                    side_cracks.add(key)
                    peak_edge = u if t == 0 else v
                    x, y = point
                    m.tube(
                        [
                            peak_edge,
                            [x * 0.984, y * 0.984, peak_edge[2] * 0.72],
                            [x * 0.955 + 0.018, y * 0.955, peak_edge[2] * 0.42],
                            [x * 0.938, y * 0.938, peak_edge[2] * 0.29],
                        ],
                        [0.029, 0.023, 0.019, 0.002],
                        "LiveCoals",
                        5,
                        (1, 0.28, 0.025),
                    )
    for i in range(7):
        a = rng.uniform(0, tau)
        p = direction(a) * rng.uniform(0.96, 1.41)
        m.rock((p[0], p[1] * 0.72, -0.006), (0.24, 0.16, 0.18), "Basalt", sides=6)


def prickle(m, center, tangent, out, width, length):
    """A flared, backward-curving hook. Bury its base inside the cane."""
    across = np.cross(tangent, out)
    verts, colors, faces = [], [], []
    for rise, back, radius, tint in (
        (0, 0, 0.21, (0.072, 0.012, 0.009)),
        (0.25, 0.015, 0.113, (0.22, 0.053, 0.018)),
        (0.56, 0.087, 0.070, (0.61, 0.21, 0.04)),
        (0.82, 0.28, 0.037, (0.86, 0.45, 0.11)),
    ):
        p = center + out * (0.61 * width + rise * length) - tangent * back * length
        for k in range(3):
            a = k * tau / 3
            verts.append(p + length * radius * (cos(a) * tangent - sin(a) * across))
            colors.append(tint)
            if rise:
                i = len(verts) - 1
                j = i - k + (k + 1) % 3
                faces.extend(((i - 3, j - 3, i), (i, j - 3, j)))
    last = len(verts)
    verts.append(center + out * (0.61 * width + length) - tangent * 0.57 * length)
    colors.append((1.0, 0.81, 0.38))
    faces.extend((last - 3 + k, last - 3 + (k + 1) % 3, last) for k in range(3))
    m.geom("Thorn", verts, faces, color=colors)


def bramble(m):
    # Keep each arch and its leaf buds in the same place across all three
    # levels. Only tessellation, small hooks and leaf density change.
    rng = m.rng
    for i in range(29):
        a = i * 2.39996 + rng.uniform(-0.31, 0.31)
        radial, side = direction(a), direction(a + pi / 2)
        foot = np.array([rng.uniform(-0.76, 0.76), rng.uniform(-0.46, 0.46), -0.075])
        high = i % 4 == 0
        height = rng.uniform(1.58, 1.92) if high else rng.uniform(0.77, 1.41)
        reach = rng.uniform(0.92, 1.74)
        bend = rng.uniform(-0.37, 0.37)
        phase = rng.uniform(0, tau)
        samples = (27 if high else 11, 8, 5)[m.detail]
        pts = []
        for t in np.linspace(0, 1, samples):
            # Spring up through the bush then trail back toward the soil.
            sweep = 0.5 - 0.5 * cos(pi * t)
            lift = sin(t * 2.91) * (1.0 + 0.043 * cos(7 * t + phase))
            curl = bend * sin(4 * t) + 0.066 * sin(9 * t + phase)
            pts.append(foot + radial * reach * sweep + side * curl + UP * height * lift)
        widths = np.interp(
            np.linspace(0, 1, samples), [0, 0.16, 0.6, 1], [0.071, 0.043, 0.028, 0.006]
        )
        m.role = "Body"
        dye = (0.32, 0.082, 0.14) if high else (0.33, 0.19, 0.093)
        m.tube(pts, widths, "Bramble", 6, dye, 0.048, limb=True)
        for j in range(10):
            # Attach to the actual polygonal stem. This keeps hooks and
            # leaflets connected even on the low-poly arch.
            t = (0.105 + j * 0.091 + rng.uniform(-0.019, 0.019)) * (samples - 1)
            k = int(t)
            axis = unit(pts[k + 1] - pts[k])
            pos = pts[k] + (t - k) * (pts[k + 1] - pts[k])
            n = unit(np.cross(axis, side))
            angle = j * 2.4 + phase
            out = n * cos(angle) + np.cross(axis, n) * sin(angle)
            size = rng.uniform(0.09, 0.165) * (1.0 if high else 0.83)
            if m.detail == 0 and (high or j in (2, 6)):
                m.role = "Body"
                width = widths[k] + (t - k) * (widths[k + 1] - widths[k])
                prickle(m, pos, axis, out, width, size)
            # Leave the high loops exposed above a skirt of broad foliage.
            if high and 2 <= j <= 6:
                continue
            m.role = "Leaves"
            for hand in ((-1, 1) if i % 2 else (1, -1)):
                turn = a + hand * rng.uniform(0.35, 1.75) + j * 1.8
                forward = direction(turn)
                length = rng.uniform(0.30, 0.57)
                shoot = forward * length + UP * rng.uniform(-0.21, 0.31)
                right = direction(turn + pi / 2)
                tint = np.array([0.57, 0.83, 0.52]) * rng.uniform(0.62, 1.0)
                if j >= 6 and i % 3 == 0:
                    tint = (1.0, 0.36, 0.19)
                m.spray(
                    "sun_fig_tree",
                    pos + 0.22 * length * right,
                    shoot,
                    right,
                    length,
                    tint,
                    0.072,
                )


def landmark(m, name):
    if name == "hearth_pavilion":
        pavilion(m)
    elif name == "wooden_bridge":
        bridge(m)
    elif name == "lineage_shrine":
        shrine(m)
    elif name == "volcanic_emberstone":
        emberstone(m)
    elif name == "bramble_thicket":
        bramble(m)
    elif name == "stepping_stones":
        for i, (x, y, a, b, h) in enumerate(
            [
                (-2.27, -0.09, 0.69, 0.54, 0.32),
                (-1.03, 0.20, 0.61, 0.67, 0.37),
                (0.19, -0.11, 0.73, 0.55, 0.31),
                (1.39, -0.25, 0.60, 0.58, 0.34),
                (2.57, 0.12, 0.65, 0.52, 0.30),
            ]
        ):
            m.role = f"Flagstone_{i + 1}"
            m.rock(
                (x, y, 0),
                (a, b, h),
                "Granite",
                0.35,
                angle=m.rng.uniform(-0.8, 0.8),
                sides=9,
            )
    elif name == "trail_cairn":
        for x, y, z, sx, sy, sz in [
            (0, 0, 0, 0.67, 0.52, 0.40),
            (0.03, 0.01, 0.35, 0.52, 0.39, 0.30),
            (-0.06, 0.02, 0.61, 0.39, 0.32, 0.30),
            (0.03, 0.01, 0.85, 0.33, 0.26, 0.24),
            (0.04, -0.04, 1.03, 0.19, 0.16, 0.26),
        ]:
            m.rock(
                (x, y, z),
                (sx, sy, sz),
                "Granite",
                0.53 if z < 0.4 else 0.28,
                angle=z * 2,
                sides=9,
            )
    elif name == "mossy_boulder_a":
        m.rock(
            (-0.18, 0.04, 0), (1.44, 1.03, 1.53), "Granite", 0.74, angle=0.27, sides=12
        )
        m.rock((0.91, 0.19, -0.04), (0.73, 0.72, 0.75), "Granite", 0.62, angle=-0.6)
        m.rock((-0.78, -0.60, 0), (0.51, 0.41, 0.38), "Granite", 0.75)
    elif name == "mossy_boulder_b":
        m.rock(
            (0.35, 0.08, 0), (1.56, 0.84, 0.97), "Basalt", 0.39, angle=-0.27, sides=9
        )
        m.rock((-0.97, 0.17, 0), (0.83, 0.59, 1.38), "Basalt", 0.48, angle=0.4, sides=7)
        m.rock((-0.19, -0.54, 0), (0.61, 0.39, 0.46), "Basalt", 0.57, angle=0.8)
    else:
        raise ValueError(name)

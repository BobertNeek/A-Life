"""Botanical geometry for hand-sized foods, regrowing plants and crop stages."""

from math import cos, pi, sin, tau

import numpy as np
from build_island_props import UP, direction, flower, leaf, oval, shell, twig
from build_sanctuary_props import beam


def garden_leaf(m, base, angle, length, width, rise, bend, tint):
    """Fold the two halves of a blade along a pale rib, with a drooping tip."""
    if getattr(m, "botanical_lod", 0):
        leaf(m, base, angle, length, width, rise, bend, "Leaf", tint)
        return
    along, cross = direction(angle), direction(angle + pi / 2)
    points, tex, faces, colors = [], [], [], []
    # A narrow root and tip keep a continuous quad strip with finite normals.
    for j, span in enumerate((0.045, 0.62, 0.93, 1.0, 0.79, 0.47, 0.018)):
        t = j / 6
        side = sin(3.2 * angle + 1.3)
        stem = (
            np.asarray(base)
            + along * length * t
            + cross * side * width * 0.17 * t * t
            + UP * (rise * t + bend * sin(pi * t) - 0.47 * width * t**3)
        )
        for k, u in enumerate((-1, -0.075, 0, 0.075, 1)):
            roll = u * side * (0.5 * t - 0.18)
            vein = 0.08 if k == 2 else 0
            lift = roll + vein - 0.36 * abs(u) + 0.09 * sin(j * 2.8) * u
            points.append(stem + span * width * (cross * u + UP * lift))
            tex.append((0.5 + 0.47 * u, 1 - t))
            value = (0.48 + 0.49 * t) * (1.36 if k == 2 else 1.0 - 0.10 * abs(u))
            colors.append(np.asarray(tint) * value)
            if j and k:
                n = len(points) - 1
                faces.extend(((n - 6, n - 1, n), (n - 6, n, n - 5)))
    m.geom("Leaf", points, faces, tex, colors)


def vine_leaf(m, p, angle, size, age):
    """Heart-shaped five-lobed melon leaf, with a raised branching vein."""
    along, cross = direction(angle), direction(angle + pi / 2)
    curl = sin(angle * 5 + age)
    length = size * (0.4 - 0.043 * age) * (1 + 0.16 * curl)
    width = length * (0.53 + 0.062 * cos(7 * angle))
    rise = size * (0.12 + 0.076 * sin(5 * angle) + 0.018 * age)
    tint = np.array([0.43 + 0.09 * age, 0.85 + 0.09 * curl, 0.52])
    if getattr(m, "botanical_lod", 0):
        leaf(m, p, angle, length, width, rise, 0.12 * size, "Leaf", tint)
        return
    start = p + UP * rise * 0.57 + along * (length * 0.15)
    twig(m, [p, start], size * 0.013, "Leaf", sides=4, tint=tint)
    points, tex, faces, colors = [], [], [], []
    # Follow the outline back toward the stalk at the two basal lobes.
    profile = (0.035, 0.77, 0.94, 0.72, 1.05, 0.86, 0.60, 0.68, 0.47, 0.29, 0.02)
    ribs = (-1, -0.61, -0.05, 0, 0.05, 0.61, 1)
    for j, span in enumerate(profile):
        t = j / (len(profile) - 1)
        for k, u in enumerate(ribs):
            edge = abs(u)
            x = t - edge * span * (0.24 - 0.22 * t)
            y = u * span + 0.12 * curl * t * t
            branch = (j - edge * 2.1) % 3.0
            vein = max(0.0, 1.0 - min(branch, 3.0 - branch) * 2.1)
            lift = (
                0.32 * sin(pi * t)
                + 0.20 * curl * t
                - 0.23 * t**3
                + span
                * (
                    0.15 * u * curl
                    - 0.18 * edge
                    + 0.07 * vein
                    + (0.075 if u == 0 else 0)
                )
            )
            points.append(
                start
                + along * length * x
                + cross * width * y
                + UP * (width * lift + rise * 0.43 * t)
            )
            tex.append((0.5 + 0.46 * u, 1 - t))
            colors.append(
                tint
                * (0.55 + 0.36 * t + 0.16 * vein + 0.12 * edge)
                * (np.array([1.79, 1.37, 1.09]) if u == 0 else 1)
            )
            if j and k:
                n = len(points) - 1
                w = len(ribs)
                faces.extend(((n - w - 1, n - 1, n), (n - w - 1, n, n - w)))
    m.geom("Leaf", points, faces, tex, colors)


def vine_blossom(m, p, angle, size):
    """A short peduncle and an unfurling tendril on the sunward runner."""
    d, side = direction(angle), direction(angle + pi / 2)
    head = p + (UP * 0.19 + side * 0.071) * size
    twig(
        m, [p, (p + head) * 0.5 + d * 0.032 * size, head], 0.011 * size, "Leaf", sides=4
    )
    flower(
        m, head, 0.12 * size * (1 + 0.13 * cos(angle * 5)), "Petal", (1, 0.54, 0.026)
    )
    if not getattr(m, "botanical_lod", 0):
        points = [p]
        for t in np.linspace(0, 1, 15):
            a = 1.65 * tau * t
            r = 0.057 * (1 - 0.48 * t)
            points.append(
                p
                + size
                * (
                    d * (0.085 + 0.24 * t)
                    + side * (r * cos(a) - 0.14)
                    + UP * (r * sin(a) + 0.10 * t)
                )
            )
        twig(m, points, 0.005 * size, "Leaf", sides=4, tint=(0.73, 1.0, 0.40))


def berry(m, c, radius, hue):
    """Tapered berry with a recessed flower scar, using the same berry draw."""
    if getattr(m, "botanical_lod", 0):
        oval(m, c, (radius,) * 3, "Berry", hue)
        return
    profile = (
        (0.18, -0.92),
        (0.62, -0.79),
        (0.95, -0.39),
        (1.0, 0.13),
        (0.83, 0.60),
        (0.48, 0.92),
        (0.15, 0.83),
    )
    points, tex, faces, colors = [], [], [], []
    for j, (r, z) in enumerate(profile):
        for k in range(10):
            a = tau * (k % 9) / 9
            w = r * (1 + 0.032 * sin(5 * a + 0.24 * j))
            points.append(c + radius * (direction(a) * w + UP * z))
            tex.append((k / 9, 1 - j / 6))
            colors.append(np.asarray(hue) * (0.46 + 0.51 * j / 6 + 0.08 * cos(a)))
            if j and k:
                n = len(points) - 1
                faces.extend(((n - 11, n - 10, n), (n - 11, n, n - 1)))
    m.geom("Berry", points, faces, tex, colors)
    for start in (0, 60):
        cap = [(0, k, k + 1) for k in range(1, 8)]
        m.geom(
            "Berry",
            points[start : start + 9],
            cap if start else [f[::-1] for f in cap],
            color=(0.18, 0.11, 0.09),
        )


def sprig(m, base, angle, size, fern=False):
    p = np.array(base)
    d = direction(angle)
    tip = p + d * size * 0.68 + UP * size * 0.63
    twig(
        m,
        [p, p + d * size * 0.28 + UP * size * 0.44, tip],
        size * 0.014,
        "Leaf",
        sides=4,
    )
    for j in range(1, 7 if fern else 5):
        t = j / (7 if fern else 5)
        mid = p + d * size * 0.68 * t + UP * size * (0.63 * t + 0.13 * sin(pi * t))
        for side in (-1, 1):
            leaf(
                m,
                mid,
                angle + side * (1.28 - 0.56 * t),
                size * (0.37 - 0.22 * t),
                size * (0.042 if fern else 0.062) * (1 - 0.4 * t),
                size * (0.10 - 0.05 * t),
                size * 0.032,
            )
    leaf(
        m,
        tip - d * size * 0.08,
        angle,
        size * 0.15,
        size * 0.029,
        size * 0.07,
        0.02 * size,
    )


def melon(m, p, s=1):
    shell(
        m,
        p,
        [
            (0.07 * s, 0),
            (0.20 * s, 0.055 * s),
            (0.255 * s, 0.17 * s),
            (0.24 * s, 0.29 * s),
            (0.16 * s, 0.38 * s),
            (0.035 * s, 0.40 * s),
        ],
        "Melon",
        24,
        lobes=10,
        depth=0.032,
        stretch=(1.17, 0.92),
    )
    twig(
        m,
        [
            np.array(p) + [0, 0, 0.397 * s],
            np.array(p) + [0.02 * s, 0, 0.45 * s],
            np.array(p) + [0.075 * s, 0.01 * s, 0.46 * s],
        ],
        0.018 * s,
        "Orchard",
    )


def root_top(m, p, s):
    for k in range(6):
        a = k * 2.4
        d = direction(a)
        base = np.array(p)
        tip = base + (d * 0.62 + UP) * s * (0.76 + 0.22 * sin(k + 1))
        twig(m, [base, tip], s * 0.031, "Leaf", sides=4)
        for j in (1, 2, 3):
            at = base + (tip - base) * (j / 4)
            for side in (-1, 1):
                leaf(
                    m,
                    at,
                    a + side * 0.87,
                    s * (0.38 - 0.054 * j),
                    s * 0.032,
                    s * 0.14,
                    s * 0.036,
                )


def moss(m, p, s, count):
    for _ in range(count):
        a = m.rng.uniform(0, tau)
        v = m.rng.uniform(0.08, 1) ** 0.5
        pos = np.asarray(p) + direction(a) * v * s * 0.67
        l = s * m.rng.uniform(0.22, 0.52)
        for j in range(3):
            leaf(
                m,
                pos,
                a + j * 2.13,
                l * 0.86,
                l * 0.18,
                l * (1.08 - v * 0.25),
                l * 0.19,
                "Sage",
                (0.79, 0.99, 0.87),
            )


def food(m, name):
    if name in ("lantern_pear", "sun_fig", "golden_peach"):
        if name == "golden_peach":
            h = 0.255
            # The depressed suture follows one cheek down from a cupped stem cavity.
            rings = [
                (0.038, 0.004),
                (0.090, 0.017),
                (0.133, 0.054),
                (0.153, 0.106),
                (0.158, 0.156),
                (0.148, 0.202),
                (0.117, 0.242),
                (0.078, 0.264),
                (0.039, 0.258),
                (0.012, 0.242),
            ]
            points = []
            uv = []
            faces = []
            for j, (r, z) in enumerate(rings):
                for k in range(31):
                    a = tau * (k % 30) / 30
                    furrow = max(0, cos(a + 1.72)) ** 19
                    rr = r * (1 - 0.114 * furrow)
                    points.append(
                        (rr * cos(a), rr * 0.96 * sin(a), z - 0.013 * furrow * (j / 9))
                    )
                    uv.append((k / 30, j / 9))
                    if j and k:
                        n = len(points) - 1
                        faces.extend([(n - 32, n - 31, n), (n - 32, n, n - 1)])
            m.geom("OrchardPeach", points, faces, uv)
            for ring, flip in [(0, True), (9, False)]:
                cap = points[ring * 31 : ring * 31 + 30]
                m.geom(
                    "OrchardPeach",
                    cap,
                    [(0, k + 1, k) if flip else (0, k, k + 1) for k in range(1, 29)],
                )
            h = 0.242
        elif name == "lantern_pear":
            h = 0.345
            shell(
                m,
                (0, 0, 0),
                [
                    (0.047, 0),
                    (0.095, 0.019),
                    (0.133, 0.057),
                    (0.148, 0.116),
                    (0.143, 0.165),
                    (0.118, 0.217),
                    (0.075, 0.261),
                    (0.045, 0.302),
                    (0.037, 0.336),
                    (0.024, h),
                ],
                "OrchardPear",
                25,
                lobes=5,
                depth=0.019,
                sweep=0.034,
            )
        else:
            h = 0.24
            shell(
                m,
                (0, 0, 0),
                [
                    (0.041, 0),
                    (0.089, 0.012),
                    (0.124, 0.044),
                    (0.137, 0.086),
                    (0.132, 0.118),
                    (0.112, 0.150),
                    (0.079, 0.178),
                    (0.046, 0.202),
                    (0.031, 0.234),
                    (0.018, h),
                ],
                "OrchardFig",
                24,
                lobes=7,
                depth=0.054,
                stretch=(1.06, 0.91),
                sweep=0.09,
            )
        twig(
            m, [(0, 0, h - 0.011), (0.009, 0, h + 0.025), (0.032, 0, h + 0.046)], 0.012
        )
        garden_leaf(
            m, (0.014, 0, h + 0.02), 0.38, 0.14, 0.041, -0.019, 0.025, (0.84, 1.0, 0.61)
        )
    elif name == "sunberry_cluster":
        for k in range(10):
            a = k * 2.4
            elev = 0.05 + (k // 3) * 0.046
            pos = direction(a) * (0.030 + 0.020 * (k // 3)) + UP * elev
            radius = 0.052 + 0.006 * cos(2.7 * k)
            berry(m, pos, radius, (0.85 + 0.14 * sin(a), 0.54 + 0.043 * k, 0.68))
            twig(m, [pos + UP * radius * 0.80, [0, 0, 0.246]], 0.005, "Leaf", sides=4)
        for angle in (0.26, 3.68):
            garden_leaf(
                m, (0, 0, 0.244), angle, 0.15, 0.048, -0.024, 0.038, (0.74, 1.0, 0.52)
            )
    elif name == "honey_melon":
        melon(m, (0, 0, 0))
    elif name == "alpine_star_berry":
        shell(
            m,
            (0, 0, 0),
            [(0.04, 0), (0.099, 0.024), (0.159, 0.086), (0.095, 0.15), (0.045, 0.163)],
            "Blueberry",
            10,
            lobes=5,
            depth=0.25,
        )
        for k in range(5):
            leaf(
                m,
                (0, 0, 0.156),
                k * tau / 5,
                0.082,
                0.017,
                0.033,
                0.025,
                "Petal",
                (0.56, 0.76, 0.77),
            )
    elif name == "sweet_root":
        shell(
            m,
            (0, 0, 0),
            [
                (0.009, 0),
                (0.026, 0.065),
                (0.06, 0.16),
                (0.091, 0.295),
                (0.085, 0.36),
                (0.046, 0.38),
            ],
            "Root",
            17,
            lobes=4,
            depth=0.038,
            sweep=0.22,
        )
        root_top(m, (0.08, 0, 0.375), 0.19)
    elif name == "lotus_bulb":
        for i, (x, z, r) in enumerate(
            [(-0.13, 0.075, 0.078), (0, 0.101, 0.106), (0.15, 0.087, 0.087)]
        ):
            oval(m, (x, 0, z), (r * 1.04, r * 0.86, r), "Ivory")
            for a in (1.3, 2.7, 4.1):
                twig(
                    m,
                    [
                        (x, 0, z * 0.65),
                        (x + 0.026 * cos(a), r * sin(a), 0.036),
                        (x + 0.050 * cos(a), r * 1.16 * sin(a), 0.013),
                    ],
                    0.004,
                    "Wicker",
                    sides=4,
                )
        twig(m, [(0.20, 0, 0.13), (0.24, 0, 0.17), (0.26, 0, 0.175)], 0.014, "Leaf")
        # The exposed rhizome face shows the air channels of a lotus root.
        oval(m, (0.137, -0.066, 0.085), (0.070, 0.011, 0.062), "Ivory", sides=12)
        for j in range(6):
            a = j * tau / 6
            oval(
                m,
                (0.137 + 0.040 * cos(a), -0.077, 0.085 + 0.036 * sin(a)),
                (0.008, 0.003, 0.012),
                "Parchment",
                (0.54, 0.48, 0.33),
                6,
            )
    elif name == "meadow_seed_pod":
        for k in range(7):
            a = k * 2.4
            pos = direction(a) * 0.040 + UP * (0.025 + 0.020 * k)
            shell(
                m,
                pos,
                [(0.009, 0), (0.044, 0.044), (0.042, 0.088), (0.007, 0.134)],
                "Parchment",
                7,
                stretch=(0.78, 1),
                sweep=0.18 * cos(a),
            )
        twig(m, [(-0.018, 0, 0.018), (0, 0, 0.24)], 0.01, "Wicker")
    elif name == "hearth_acorn":
        shell(
            m,
            (0, 0, 0),
            [
                (0.012, 0),
                (0.068, 0.028),
                (0.103, 0.115),
                (0.099, 0.164),
                (0.074, 0.185),
            ],
            "Acorn",
            18,
        )
        shell(
            m,
            (0, 0, 0.144),
            [
                (0.095, 0),
                (0.111, 0.014),
                (0.107, 0.047),
                (0.077, 0.075),
                (0.032, 0.082),
            ],
            "Wicker",
            20,
            lobes=9,
            depth=0.026,
        )
        twig(m, [(0, 0, 0.219), (0.017, 0.004, 0.263)], 0.015)
    elif name == "pine_nut_cone":
        shell(
            m,
            (0, 0, 0),
            [(0.043, 0), (0.073, 0.053), (0.079, 0.15), (0.056, 0.24), (0.014, 0.29)],
            "Orchard",
            12,
        )
        for i in range(29):
            t = i / 30
            a = i * 2.40
            p = direction(a) * (0.037 + 0.02 * sin(pi * t)) + UP * (0.043 + 0.219 * t)
            leaf(
                m,
                p,
                a,
                0.057 + 0.027 * sin(pi * t),
                0.035,
                0.042,
                0.003,
                "Leather",
                (1, 0.83, 0.62),
            )
        for x, y in [(-0.095, -0.085), (-0.044, -0.12)]:
            oval(m, (x, y, 0.018), (0.028, 0.019, 0.018), "Parchment", sides=7)
    elif name == "golden_chantrelle":
        shell(
            m,
            (0, 0, 0),
            [
                (0.045, 0),
                (0.039, 0.06),
                (0.044, 0.14),
                (0.077, 0.207),
                (0.152, 0.254),
                (0.163, 0.277),
                (0.094, 0.264),
                (0.023, 0.205),
            ],
            "Trumpet",
            40,
            lobes=7,
            depth=0.075,
            ripple=0.084,
            sweep=0.07,
        )
        for k in range(17):
            a = k * tau / 17
            d = direction(a)
            twig(
                m,
                [
                    d * 0.043 + UP * 0.118,
                    d * 0.074 + UP * 0.20,
                    d * 0.142 + UP * (0.251 + 0.009 * sin(7 * a)),
                ],
                0.005,
                "Trumpet",
                sides=4,
                tint=(1, 0.81, 0.47),
            )
    elif name == "salve_moss_sprig":
        for k in range(7):
            d = direction(k * 2.4)
            p = d * 0.058 + UP * 0.021
            oval(m, p, (0.055, 0.046, 0.031), "Moss", (0.58, 0.85, 0.61), 7)
        moss(m, (0, 0, 0), 0.19, 6)
        twig(
            m,
            [(-0.07, 0.02, 0.006), (0, 0, 0.016), (0.094, -0.018, 0.019)],
            0.012,
            "Sage",
        )
    elif name == "venom_puff_shroom":
        shell(
            m,
            (0, 0, 0),
            [(0.056, 0), (0.063, 0.045), (0.039, 0.17), (0.030, 0.26), (0.051, 0.31)],
            "Ivory",
            14,
            sweep=0.05,
        )
        shell(
            m,
            (0.013, 0, 0.24),
            [(0.037, 0), (0.076, 0.011), (0.04, 0.043)],
            "Spore",
            12,
            ripple=0.10,
            lobes=5,
        )
        shell(
            m,
            (0.018, 0, 0.282),
            [
                (0.035, 0),
                (0.138, 0.006),
                (0.152, 0.067),
                (0.123, 0.135),
                (0.066, 0.176),
                (0.018, 0.182),
            ],
            "Spore",
            23,
            lobes=6,
            depth=0.042,
        )
        for k in range(12):
            a = k * 2.4
            r = 0.117 if k < 8 else 0.071
            oval(
                m,
                (0.018 + r * cos(a), r * sin(a), 0.39 if k < 8 else 0.435),
                (0.020, 0.019, 0.014),
                "Spore",
                (0.66, 0.46, 0.86),
                6,
            )
    elif name == "spoiled_fruit":
        shell(
            m,
            (0, 0, 0),
            [
                (0.057, 0),
                (0.119, 0.027),
                (0.137, 0.075),
                (0.10, 0.132),
                (0.064, 0.146),
                (0.028, 0.110),
            ],
            "Decay",
            23,
            lobes=7,
            depth=0.13,
            ripple=0.085,
        )
        twig(m, [(0, 0, 0.116), (0.014, 0, 0.16), (0.057, 0, 0.166)], 0.012)
        leaf(
            m,
            (0.026, 0, 0.15),
            2.5,
            0.096,
            0.022,
            -0.052,
            0.006,
            "Parchment",
            (0.35, 0.32, 0.15),
        )
    elif name == "hearthling_egg":
        shell(
            m,
            (0, 0, 0),
            [
                (0.067, 0),
                (0.154, 0.048),
                (0.193, 0.14),
                (0.194, 0.245),
                (0.161, 0.344),
                (0.107, 0.427),
                (0.050, 0.464),
                (0.013, 0.472),
            ],
            "Shell",
            26,
            sweep=0.055,
        )


def tilled_soil(m):
    # Sample the furrows as one continuous surface. Project in metres to
    # keep the grain consistent through the crests and the troughs.
    rng = np.random.default_rng(2491)
    points, colors, tex, faces = [], [], [], []
    for j, y in enumerate(np.linspace(-0.629, 0.629, 19)):
        for i, x in enumerate(np.linspace(-0.99, 0.99, 43)):
            px = x + rng.uniform(-0.011, 0.011)
            py = y + rng.uniform(-0.012, 0.012)
            ridge = 0.5 + 0.5 * cos(tau * (px + 0.015 * sin(11 * py)) / 0.33)
            h = 0.188 + 0.028 * ridge + rng.uniform(-0.006, 0.006)
            points.append((px, py, h))
            tex.append((px * 2.7, py * 2.7))
            edge = max(abs(px), abs(py) / 0.63)
            value = (
                (0.44 + 0.42 * ridge) * rng.uniform(0.79, 1.1) * (1 - 0.52 * edge**12)
            )
            colors.append((value, value * 0.82, value * 0.70))
            if i and j:
                n = len(points) - 1
                faces.extend(((n - 44, n - 43, n), (n - 44, n, n - 1)))
    m.geom("Soil", points, faces, tex, colors)
    for index in rng.choice(len(points), 64, replace=False):
        px, py, h = points[index]
        if abs(px) < 0.92 and abs(py) < 0.56:
            size = rng.uniform(0.009, 0.026)
            # Broken clods use the existing soil batch.
            t = rng.uniform(0.37, 0.97)
            tip = (px + size * 0.25, py, h + size * 0.68)
            base = [
                (px + size * cos(a), py + 0.73 * size * sin(a), h - 0.006)
                for a in (0, 1.5, 3.1, 4.9)
            ]
            m.geom(
                "Soil",
                [*base, tip],
                [(k, (k + 1) % 4, 4) for k in range(4)],
                color=(t, t * 0.91, t * 0.73),
            )


def vegetation(m, name):
    lod = getattr(m, "botanical_lod", 0)
    if name == "garden_bed_wood":
        for y in (-0.68, 0.68):
            beam(m, (-1.09, y, 0.083), (1.09, y, 0.083), 0.14, 0.334)
        for x in (-1.03, 1.03):
            beam(m, (x, -0.64, 0.08), (x, 0.64, 0.08), 0.12, 0.33)
        tilled_soil(m)
        for x in (-1, 1):
            for y in (-0.68, 0.68):
                twig(m, [(x, y, -0.015), (x + 0.014, y, 0.33)], 0.055, "Orchard")
        # A split rail and small pegs reinforce the raised bed. The planting
        # surface and the crop pivots stay at their authored height.
        for y in (-0.68, 0.68):
            beam(
                m,
                (-1.095, y, 0.155),
                (1.095, y, 0.155),
                0.147,
                0.021,
                tint=(0.40, 0.26, 0.17),
            )
            for x in (-0.94, 0.94):
                for z in (0.084, 0.202):
                    beam(
                        m,
                        (x, y - 0.085, z),
                        (x, y + 0.085, z),
                        0.027,
                        0.027,
                        tint=(0.29, 0.23, 0.18),
                    )
    elif name in (
        "crop_seed",
        "crop_sprout",
        "crop_bloom",
        "crop_ripe",
        "honey_melon_vine",
    ):
        stage = {
            "crop_seed": 0,
            "crop_sprout": 1,
            "crop_bloom": 2,
            "crop_ripe": 3,
            "honey_melon_vine": 4,
        }[name]
        if not stage:
            for x, y in [(-0.055, 0), (0.050, 0.022), (0, -0.054)]:
                oval(m, (x, y, 0.022), (0.027, 0.041, 0.023), "Parchment", sides=8)
            return
        size = [0, 0.16, 0.43, 0.59, 0.84][stage]
        for k in range(2 if stage == 1 else (5, 4, 3)[lod]):
            a = k * 2.4
            d = direction(a)
            pts = [
                d * size * t
                + direction(a + pi / 2) * (0.09 * size * sin(5 * t))
                + UP * (0.018 + 0.055 * sin(pi * t))
                for t in (0, 0.24, 0.48, 0.74, 1)
            ]
            twig(m, pts, 0.011 if stage < 3 else 0.018, "Leaf", sides=5)
            for j, p in enumerate(pts[1:]):
                b = a + (-1) ** j * (1.09 + 0.25 * sin(5 * k + j))
                vine_leaf(m, p, b, size, j)
            if stage >= 2:
                vine_blossom(m, pts[-2], a, size)
            if stage == 4:
                a = k * 2.4
                for j in (1, 2, 3):
                    b = a + (-1) ** j * 0.88
                    m.spray(
                        "MelonShoot",
                        pts[j],
                        direction(b) * 0.32 + UP * 0.23,
                        direction(b + pi / 2),
                        0.29,
                        bend=0.048,
                    )
            if stage >= 3 and k in (1, 3):
                fruit = pts[3].copy()
                fruit[2] = 0.0
                melon(
                    m, fruit, (0.51 if stage == 3 else 0.70) * (0.86 if k == 1 else 1)
                )
    elif name in ("sunberry_bush", "coastal_shrub"):
        coastal = name == "coastal_shrub"
        for k in range(([13, 8, 5] if coastal else [17, 10, 6])[lod]):
            a = k * 2.4
            d = direction(a)
            reach = m.rng.uniform(0.22, 0.69)
            height = m.rng.uniform(0.22, 0.47) if coastal else m.rng.uniform(0.39, 0.88)
            base = d * 0.12
            mid = d * reach * 0.55 + UP * height * 0.56
            tip = d * reach + UP * height
            twig(m, [base, mid, tip], 0.019 if coastal else 0.026, end=0.004)
            mat = "SaltSpray" if coastal else "SunberryShoot"
            for branch in (-1, 0, 1):
                bearing = a + branch * 1.14
                origin = mid * 0.64 + tip * 0.36 if branch else mid
                axis = direction(bearing) * (0.27 if coastal else 0.37) + UP * (
                    0.20 if coastal else 0.38
                )
                m.spray(
                    mat,
                    origin,
                    axis,
                    direction(bearing + pi / 2),
                    0.31 if coastal else 0.39,
                    bend=0.047,
                )
            for j in range(0, 7, (1, 2, 3)[lod]):
                p = mid + (tip - mid) * j / 7
                b = a + (-1) ** j * 1.14
                if coastal:
                    leaf(m, p, b, 0.19, 0.036, 0.038, 0.059, "Leaf", (0.66, 0.83, 0.64))
                else:
                    garden_leaf(
                        m,
                        p,
                        b + 0.29 * sin(k + j),
                        0.217 + 0.035 * cos(j),
                        0.060,
                        0.018 + 0.057 * sin(3 * k + j),
                        0.046,
                        (0.59 + 0.13 * sin(b), 0.76 + 0.03 * j, 0.68),
                    )
                if not coastal and j in (1, 4):
                    center = p + direction(b) * 0.095 - UP * 0.028
                    twig(m, [p, center + UP * 0.029], 0.004, "Leaf", sides=4)
                    m.role = "Ripe_berries"
                    berry(m, center, 0.043, (0.91 + 0.08 * cos(b), 0.76, 0.66))
                    m.role = "Body"
    elif name == "sweet_root_tuft":
        for p in [(-0.12, 0, 0), (0.09, 0.08, 0), (0.12, -0.13, 0)]:
            oval(m, p, (0.073, 0.068, 0.045), "Root")
            root_top(m, p, 0.31)
    elif name == "woodland_fern":
        for i in range((11, 7, 4)[lod]):
            sprig(m, (0, 0, 0), i * 2.4, m.rng.uniform(0.57, 0.95), True)
    elif name == "salve_moss_cushion":
        for k in range((7, 5, 3)[lod]):
            p = direction(k * 2.4) * (0.08 + 0.16 * (k % 3))
            oval(m, p, (0.23, 0.19, 0.094), "Moss", (0.68, 1, 0.72))
            for j in range(4):
                a = k * 2.4 + j * 1.57
                m.spray(
                    "MossFeathers",
                    p + UP * 0.047,
                    direction(a) * 0.19 + UP * 0.098,
                    direction(a + pi / 2),
                    0.22,
                    (0.76, 1, 0.83),
                    0.03,
                )
            moss(m, p + UP * 0.04, 0.24, (4, 2, 1)[lod])
    elif name in ("marsh_reeds", "meadow_seed_grass"):
        reeds = name == "marsh_reeds"
        for k in range((16, 9, 5)[lod]):
            a = k * 2.4
            d = direction(a)
            base = d * m.rng.uniform(0.035, 0.32)
            h = m.rng.uniform(0.72, 1.55) if reeds else m.rng.uniform(0.37, 0.81)
            tip = base + d * 0.12 + UP * h
            twig(
                m,
                [base, base + d * 0.03 + UP * h * 0.52, tip],
                0.013 if reeds else 0.007,
                "Leaf" if reeds else "Wicker",
                sides=4,
            )
            for j in range(2):
                leaf(
                    m,
                    base + UP * 0.03,
                    a + j * 1.3,
                    h * 0.35,
                    h * 0.021,
                    h * 0.72,
                    h * 0.20,
                )
            if reeds:
                oval(
                    m,
                    tip - UP * 0.062,
                    (0.031, 0.033, 0.134),
                    "Leather",
                    (0.67, 0.53, 0.36),
                    8,
                )
            else:
                for j in range(7):
                    b = a + j * 2.4
                    p = tip - UP * (0.155 - 0.02 * j)
                    leaf(
                        m,
                        p,
                        b,
                        0.052,
                        0.014,
                        0.065,
                        0.012,
                        "Parchment",
                        (1, 0.84, 0.44),
                    )
    elif name == "lotus_pad_bloom":
        for k in range(3):
            a = k * 2.23
            r = 0.19 + 0.045 * k
            p = direction(a) * 0.23
            ring = [
                p
                + direction(a + 0.18 + j * (tau - 0.4) / 22)
                * r
                * (1 + 0.03 * sin(j * 2))
                + UP * (0.014 + 0.007 * sin(j * 0.7))
                for j in range(23)
            ]
            m.geom(
                "Leaf",
                [p + UP * 0.005, *ring],
                [(0, j + 1, j + 2) for j in range(22)],
                color=(0.55, 0.93, 0.76),
            )
        for j in range(3):
            for i in range(8 - j):
                leaf(
                    m,
                    (0, 0, 0.07 + 0.019 * j),
                    i * tau / (8 - j) + j * 0.34,
                    0.155 - 0.029 * j,
                    0.049 - 0.006 * j,
                    0.038 + 0.040 * j,
                    0.023,
                    "Petal",
                    (1, 0.47 + 0.10 * j, 0.56 + 0.08 * j),
                )
        oval(m, (0, 0, 0.165), (0.039, 0.039, 0.023), "Pollen", (0.99, 0.63, 0.17))
    elif name == "wildflower_patch":
        for k in range((25, 12, 6)[lod]):
            a = k * 2.4
            b = direction(a) * m.rng.uniform(0.05, 0.59)
            h = m.rng.uniform(0.14, 0.42)
            p = b + direction(a + 0.55) * 0.056 + UP * h
            twig(m, [b, p], 0.005, "Leaf", sides=4)
            leaf(m, b, a, 0.15, 0.030, 0.090, 0.047)
            flower(
                m,
                p,
                0.059,
                "Petal",
                [
                    (1, 0.89, 0.65),
                    (0.91, 0.45, 0.47),
                    (0.65, 0.63, 0.95),
                    (1, 0.68, 0.16),
                ][k % 4],
            )

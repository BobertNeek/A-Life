"""Carved, stitched and woven objects for the sanctuary."""

from math import cos, pi, sin, tau

import numpy as np
from build_island_props import UP, direction, flower, leaf, oval, shell, twig
from build_sanctuary_props import beam


def hoop(m, c, r, cord, mat, vertical=False, squash=1, tint=(1, 1, 1), count=32):
    c = np.array(c)
    pts = []
    uv = []
    faces = []
    for j in range(count + 1):
        a = tau * j / count
        for k in range(7):
            b = tau * k / 6
            radial = r + cord * cos(b)
            v = [radial * cos(a), radial * sin(a) * squash, cord * sin(b)]
            if vertical:
                v = [v[0], -v[2], v[1]]
            pts.append(c + v)
            uv.append((j / count * 3, k / 6))
            if j and k:
                i = len(pts) - 1
                faces.extend([(i - 8, i - 1, i), (i - 8, i, i - 7)])
    m.geom(mat, pts, faces, uv, tint)


def bowl(m, r, h, mat, tint=(1, 1, 1), stretch=(1, 1)):
    shell(
        m,
        (0, 0, 0),
        [
            (r * 0.65, 0),
            (r * 0.88, h * 0.15),
            (r, h * 0.76),
            (r * 0.98, h),
            (r * 0.84, h * 0.97),
            (r * 0.72, h * 0.50),
            (r * 0.35, h * 0.35),
            (0.015, h * 0.34),
        ],
        mat,
        34,
        color=tint,
        lobes=7,
        depth=0.025,
        stretch=stretch,
    )


def handcraft(m, name):
    if name == "stitched_ball":
        r = 0.20
        # Eight leather gores. Cream saddle stitches cross their contrasting seams.
        for j in range(8):
            points = []
            uv = []
            faces = []
            for k in range(11):
                lat = -pi * 0.493 + pi * 0.986 * k / 10
                for i in range(5):
                    a = tau * (j + i / 4) / 8 + 0.14 * sin(2 * lat)
                    points.append(
                        [r * cos(lat) * cos(a), r * cos(lat) * sin(a), r + r * sin(lat)]
                    )
                    uv.append((i / 4, k / 10))
                    if k and i:
                        n = len(points) - 1
                        faces.extend([(n - 6, n - 5, n), (n - 6, n, n - 1)])
            m.geom(
                "Leather" if j % 3 else "Madder",
                points,
                faces,
                uv,
                (1, 0.91, 0.77) if j % 2 else (0.76, 0.79, 0.72),
            )
            for k in range(1, 10):
                p = []
                for off in (-1, 1):
                    lat = -pi * 0.5 + pi * k / 10 + off * 0.015
                    a = j * tau / 8 + 0.14 * sin(2 * lat) + off * 0.045
                    p.append(
                        [
                            (r + 0.001) * cos(lat) * cos(a),
                            (r + 0.001) * cos(lat) * sin(a),
                            r + (r + 0.001) * sin(lat),
                        ]
                    )
                twig(m, p, 0.0034, "Parchment", sides=4)
        for z in (0.001, 2 * r - 0.001):
            oval(m, (0, 0, z), (0.016, 0.016, 0.003), "Leather", sides=7)
    elif name == "wooden_bell_wheel":
        r = 0.27
        c = np.array([0, 0, 0.31])
        hoop(m, c, r, 0.043, "Timber", True)
        hoop(m, c + [0, -0.026, 0], r, 0.013, "Wicker", True)
        for a in (0.23, 2.91, 4.71):
            end = c + [r * cos(a), 0, r * sin(a)]
            twig(m, [c, end], 0.024, "Timber", sides=8)
        oval(m, c, (0.048, 0.061, 0.047), "Timber")
        twig(m, [c + [0, -0.048, 0.015], c + [0, -0.068, -0.046]], 0.01, "Leather")
        shell(
            m,
            c + [0, -0.075, -0.15],
            [(0.068, 0), (0.067, 0.02), (0.048, 0.052), (0.042, 0.094), (0.016, 0.108)],
            "Brass",
            18,
        )
        oval(m, c + [0, -0.075, -0.15], (0.016, 0.016, 0.020), "Iron")
    elif name == "woven_plush_doll":
        oval(
            m, (0, 0.005, 0.192), (0.124, 0.099, 0.154), "Wool", (0.94, 0.81, 0.56), 16
        )
        oval(
            m, (0, -0.018, 0.377), (0.117, 0.101, 0.112), "Wool", (0.98, 0.87, 0.66), 16
        )
        for side in (-1, 1):
            shell(
                m,
                (side * 0.054, -0.006, 0.443),
                [(0.026, 0), (0.035, 0.064), (0.033, 0.133), (0.012, 0.187)],
                "Wool",
                12,
                color=(0.94, 0.78, 0.52),
                sweep=side * 0.27,
                stretch=(1, 0.47),
            )
            leaf(
                m,
                (side * 0.056, -0.025, 0.456),
                0 if side == 1 else pi,
                0.04,
                0.014,
                0.145,
                0.015,
                "Madder",
                (0.81, 0.70, 0.68),
            )
            oval(m, (side * 0.052, -0.102, 0.392), (0.013, 0.008, 0.014), "Iron")
            oval(
                m,
                (side * 0.125, -0.01, 0.232),
                (0.049, 0.056, 0.085),
                "Wool",
                (0.94, 0.78, 0.56),
            )
            oval(
                m,
                (side * 0.081, -0.071, 0.055),
                (0.067, 0.095, 0.056),
                "Wool",
                (0.89, 0.72, 0.52),
            )
        oval(m, (0, -0.115, 0.358), (0.021, 0.014, 0.014), "Leather")
        hoop(m, (0, -0.004, 0.311), 0.091, 0.023, "Madder", squash=0.93)
        leaf(
            m,
            (0.035, -0.083, 0.309),
            -0.75,
            0.071,
            0.025,
            -0.101,
            0.006,
            "Madder",
            (1, 0.90, 0.72),
        )
    elif name == "toy_drum":
        for a in (0, 2.1, 4.2):
            d = direction(a)
            twig(
                m,
                [d * 0.31 + UP * 0.018, d * 0.25 + UP * 0.24],
                0.052,
                "Orchard",
                sides=8,
            )
        shell(
            m,
            (0, 0, 0.14),
            [(0.24, 0), (0.31, 0.06), (0.34, 0.25), (0.30, 0.45)],
            "Oak",
            24,
        )
        shell(
            m,
            (0, 0, 0.55),
            [(0.303, 0), (0.326, 0.034), (0.310, 0.048), (0.011, 0.051)],
            "Parchment",
            26,
        )
        for z, r in ((0.22, 0.313), (0.56, 0.315)):
            hoop(m, (0, 0, z), r, 0.018, "Leather")
        for k in range(12):
            a = k * tau / 12
            twig(
                m,
                [
                    direction(a) * 0.326 + UP * 0.55,
                    direction(a + 0.095) * 0.349 + UP * 0.39,
                    direction(a + 0.21) * 0.327 + UP * 0.23,
                    direction(a + 0.33) * 0.349 + UP * 0.39,
                    direction(a + 0.47) * 0.326 + UP * 0.55,
                ],
                0.012,
                "Wicker",
                sides=5,
            )
    elif name in ("wind_chime_arch", "rope_swing"):
        swing = name == "rope_swing"
        width = 1.29 if swing else 1.04
        h = 2.55 if swing else 2.12
        for side in (-1, 1):
            twig(
                m,
                [
                    (side * (width + 0.12), 0.10, -0.045),
                    (side * width, 0, h * 0.57),
                    (side * (width - 0.057), 0.035, h),
                ],
                0.10,
                "Orchard",
                0.079,
                10,
            )
            twig(
                m,
                [
                    (side * (width - 0.01), 0, h * 0.71),
                    (side * (width - 0.43), 0.018, h),
                ],
                0.054,
                "Timber",
            )
        beam(
            m,
            (-width - 0.20, 0.04, h),
            (width + 0.23, 0.015, h + 0.06),
            0.15,
            0.16,
            "Oak",
        )
        if swing:
            for side in (-1, 1):
                x = side * 0.38
                twig(
                    m,
                    [(x, 0, h + 0.01), (x, -0.025, 1.36), (x, -0.07, 0.65)],
                    0.021,
                    "Wicker",
                    sides=8,
                )
                for y in (-0.15, 0.15):
                    twig(m, [(x, -0.07, 0.71), (x, y - 0.07, 0.55)], 0.016, "Wicker")
            beam(m, (-0.51, -0.07, 0.52), (0.51, -0.07, 0.52), 0.40, 0.08, "Timber")
        else:
            for i in range(7):
                x = (i - 3) * 0.185
                top = h - 0.27 - 0.05 * cos(i)
                length = 0.38 + 0.12 * sin(i + 0.5) + i * 0.040
                twig(m, [(x, 0.02, h), (x, 0, top)], 0.006, "Wicker")
                r = 0.038 if i % 2 else 0.051
                shell(
                    m,
                    (x, 0, top - length),
                    [(r, 0), (r, length), (r * 0.73, length), (r * 0.73, 0.025)],
                    "Brass" if i % 2 else "Timber",
                    12,
                )
            oval(m, (0, -0.09, 1.05), (0.068, 0.037, 0.070), "Timber")
            twig(m, [(0, -0.07, h), (0, -0.09, 0.94)], 0.007, "Wicker")
    elif name == "floating_leaf_boat":
        pts = []
        faces = []
        uv = []
        for j in range(13):
            t = j / 12
            w = 0.011 + 0.111 * sin(pi * t) ** 0.8
            for i in range(5):
                s = (i - 2) / 2
                pts.append(
                    [
                        (t - 0.5) * 0.55,
                        s * w,
                        0.013 + 0.046 * s * s + 0.073 * abs(2 * t - 1) ** 2,
                    ]
                )
                uv.append((t, (s + 1) * 0.5))
                if j and i:
                    k = len(pts) - 1
                    faces.extend([(k - 6, k - 1, k), (k - 6, k, k - 5)])
        m.geom("Orchard", pts, faces, uv)
        for sign in (-1, 1):
            indices = [j * 5 + (0 if sign < 0 else 4) for j in range(13)]
            twig(m, [pts[i] for i in indices], 0.009, "Wicker", sides=5)
        twig(m, [(0.035, 0, 0.024), (0.006, 0.012, 0.292)], 0.009, "Orchard")
        sail = [
            (0.005, 0.009, 0.275),
            (-0.044, -0.023, 0.172),
            (-0.143, 0.017, 0.087),
            (0.022, 0.016, 0.108),
        ]
        m.geom(
            "Leaf",
            sail,
            [(0, 1, 3), (1, 2, 3)],
            [(0.52, 0), (0, 0.5), (0.13, 0.99), (0.98, 0.84)],
        )
    elif name == "singing_stone_plate":
        bowl(m, 0.57, 0.15, "LichenGranite", stretch=(1, 0.89))
        shell(
            m,
            (0, 0, 0.063),
            [(0.39, 0), (0.425, 0.022), (0.414, 0.036), (0.018, 0.036)],
            "Basalt",
            24,
            stretch=(1, 0.89),
        )
        # A set of concentric hand-inlaid arcs surrounds the struck centre.
        for j in range(3):
            r = 0.12 + j * 0.071
            twig(
                m,
                [
                    direction(a) * r + [0, 0, 0.103]
                    for a in np.linspace(0.31 + j * 0.55, 5.10 + j * 0.27, 18)
                ],
                0.007,
                "Brass",
                sides=5,
            )
    elif name == "celestial_sundial_ring":
        m.rock((0, 0, 0.01), (0.94, 0.78, 0.37), "Granite", 0.54, sides=14)
        shell(
            m,
            (0, 0, 0.30),
            [(0.55, 0), (0.42, 0.16), (0.38, 0.22), (0.60, 0.25), (0.64, 0.31)],
            "Granite",
            24,
        )
        hoop(m, (0, 0, 0.625), 0.51, 0.036, "Brass")
        for k in range(16):
            a = k * tau / 16
            d = direction(a)
            twig(
                m,
                [d * 0.35 + UP * 0.62, d * (0.44 if k % 2 else 0.48) + UP * 0.63],
                0.009,
                "Iron",
                sides=4,
            )
        hoop(m, (0, 0, 1.11), 0.50, 0.065, "Orchard", True)
        hoop(m, (0, -0.030, 1.11), 0.495, 0.017, "Brass", True)
        beam(m, (-0.35, 0, 0.76), (0.33, 0, 1.46), 0.032, 0.034, "Brass")
        oval(m, (0, 0, 1.10), (0.062, 0.071, 0.062), "Brass")
    elif name in ("woven_nest_bed", "egg_incubator_cradle", "stone_dew_bowl"):
        nest = name == "woven_nest_bed"
        bowl_only = name == "stone_dew_bowl"
        r = 0.80 if nest else 0.46 if bowl_only else 0.55
        h = 0.27 if nest else 0.30 if bowl_only else 0.42
        bowl(m, r, h, "Wicker" if nest else "LichenGranite", stretch=(1, 0.84))
        if bowl_only:
            shell(
                m,
                (0, 0, h * 0.68),
                [(r * 0.79, 0), (r * 0.80, 0.004), (0.012, 0.005)],
                "Water",
                28,
                (0.13, 0.41, 0.33),
                stretch=(1, 0.84),
            )
            leaf(m, (0.04, 0.03, h * 0.71), 0.4, 0.095, 0.031, 0, 0.006)
        else:
            oval(
                m,
                (0, 0, h * 0.48),
                (r * 0.81, r * 0.65, h * 0.24),
                "Moss" if nest else "Wool",
                (0.88, 0.91, 0.72),
            )
            for j in range(4):
                hoop(
                    m,
                    (0, 0, h * (0.72 + j * 0.082)),
                    r * (0.97 - j * 0.021),
                    0.020,
                    "Wicker",
                    squash=0.84,
                )
            for k in range(18):
                a = k * tau / 18
                p = np.array([r * 0.96 * cos(a), r * 0.80 * sin(a), h * 0.90])
                leaf(
                    m,
                    p,
                    a + pi + 0.51,
                    r * 0.28,
                    r * 0.032,
                    -h * 0.19,
                    0.020,
                    "Wicker" if nest else "Parchment",
                    (1, 0.85, 0.64),
                )
            if not nest:
                for a in (-2.45, -1.57, -0.68):
                    p = direction(a) * r * 0.89 + UP * 0.09
                    oval(m, p, (0.048, 0.032, 0.024), "AmberGlass", (0.80, 0.27, 0.035))
    elif name == "camp_lantern":
        m.rock((-0.16, 0, 0), (0.27, 0.24, 0.13), "Granite", 0.50)
        twig(
            m,
            [(-0.15, 0, 0.04), (-0.15, 0, 0.60), (-0.19, 0, 1.39)],
            0.069,
            "Timber",
            0.054,
            9,
        )
        beam(m, (-0.26, 0, 1.37), (0.26, 0, 1.41), 0.083, 0.094)
        twig(m, [(-0.14, 0, 1.13), (0.13, 0, 1.38)], 0.037, "Timber")
        hoop(m, (0.18, 0, 1.30), 0.068, 0.012, "Iron", True)
        for z, r in ((0.73, 0.137), (1.15, 0.15)):
            shell(
                m,
                (0.18, 0, z),
                [(r * 0.68, 0), (r, 0.027), (r * 0.85, 0.055)],
                "Iron",
                8,
            )
        shell(
            m,
            (0.18, 0, 0.775),
            [(0.087, 0), (0.112, 0.056), (0.113, 0.28), (0.093, 0.38)],
            "AmberGlass",
            8,
            (0.99, 0.51, 0.08),
        )
        shell(
            m, (0.18, 0, 1.177), [(0.163, 0), (0.110, 0.061), (0.036, 0.091)], "Iron", 8
        )
        for k in range(4):
            a = k * pi / 2 + 0.4
            d = direction(a)
            twig(
                m,
                [
                    [0.18, 0, 0.773] + d * 0.10,
                    [0.18, 0, 0.91] + d * 0.124,
                    [0.18, 0, 1.15] + d * 0.105,
                ],
                0.010,
                "Iron",
            )
    elif name == "memorial_blossom_stone":
        m.rock((0, 0, 0), (0.42, 0.31, 0.15), "Granite", 0.62)
        shell(
            m,
            (0, 0, 0.075),
            [(0.24, 0), (0.28, 0.23), (0.235, 0.50), (0.151, 0.63), (0.045, 0.66)],
            "LichenGranite",
            14,
            stretch=(1, 0.52),
            sweep=0.08,
        )
        for k in range(7):
            a = k * 2.4
            d = direction(a)
            p = d * 0.25 + UP * 0.08
            q = p + d * 0.12 + UP * (0.15 + 0.12 * (k % 3))
            twig(m, [p, q], 0.009, "Orchard")
            flower(m, q, 0.077, tint=(1, 0.54, 0.59))
        for side in (-1, 1):
            leaf(
                m,
                (0, -0.126, 0.32),
                0 if side > 0 else pi,
                0.13,
                0.028,
                0.10,
                0.015,
                "Parchment",
                (0.77, 0.70, 0.55),
            )

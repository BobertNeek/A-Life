"""Jointed prey, freshwater fliers and the hanging paper colony."""

from math import cos, sin, tau
import numpy as np

from build_island_wildlife import flight_membranes, sided


def insect_leg(a, points, radii, s, tex="chestnut"):
    a.tube(tex, sided(points, s), radii, 5)


def beetle(a):
    a.profile(
        "jade",
        [
            (-0.75, 0.15, 0.19, 0.44),
            (-0.56, 0.32, 0.13, 0.63),
            (-0.33, 0.46, 0.1, 0.69),
            (-0.06, 0.5, 0.12, 0.81),
            (0.35, 0.47, 0.14, 0.76),
            (0.64, 0.31, 0.18, 0.57),
            (0.76, 0.07, 0.18, 0.35),
        ],
        18,
    )
    # Twin convex wing covers and the copper suture along their backs.
    for s in (-1, 1):
        a.oval("jade", (0.18, s * 0.195, 0.44), (0.54, 0.28, 0.345), 12, 7, -0.06)
        a.tube(
            "gold",
            sided(
                [
                    (-0.28, 0.035, 0.735),
                    (0.02, 0.024, 0.79),
                    (0.34, 0.04, 0.75),
                    (0.65, 0.08, 0.52),
                ],
                s,
            ),
            [0.011, 0.012, 0.009, 0.004],
            5,
        )
        for i, x in enumerate((-0.46, -0.03, 0.39)):
            insect_leg(
                a,
                [
                    (x, 0.25, 0.29),
                    (x - 0.11 + i * 0.08, 0.48, 0.25),
                    (x - 0.22 + i * 0.20, 0.65, 0.045),
                    (x - 0.35 + i * 0.26, 0.77, 0.015),
                ],
                [0.073, 0.050, 0.027, 0.013],
                s,
            )
        insect_leg(
            a,
            [(-0.66, 0.14, 0.38), (-0.80, 0.22, 0.46), (-0.88, 0.31, 0.58)],
            [0.023, 0.020, 0.016],
            s,
        )
        a.oval("chestnut", (-0.9, s * 0.32, 0.59), (0.082, 0.041, 0.043), 7, 4)
    a.eyes(-0.64, 0.213, 0.425, 0.073)


def hopper(a):
    a.profile(
        "emerald",
        [
            (-0.85, 0.065, 0.48, 0.70),
            (-0.72, 0.21, 0.34, 0.83),
            (-0.57, 0.19, 0.38, 0.79),
            (-0.47, 0.23, 0.33, 0.72),
            (-0.23, 0.21, 0.36, 0.74),
            (0.2, 0.17, 0.36, 0.62),
            (0.7, 0.13, 0.32, 0.49),
            (0.92, 0.02, 0.35, 0.4),
        ],
    )
    for s in (-1, 1):
        a.plate(
            "emerald",
            sided(
                [
                    (-0.34, 0.12, 0.72),
                    (-0.02, 0.24, 0.64),
                    (0.86, 0.14, 0.4),
                    (0.97, 0.055, 0.37),
                    (0.43, 0.046, 0.59),
                ],
                s,
            ),
            (-0.02, s * 0.17, 0.65),
        )
        insect_leg(
            a,
            [
                (-0.42, 0.13, 0.42),
                (-0.68, 0.29, 0.25),
                (-0.63, 0.38, 0.03),
                (-0.78, 0.40, 0.025),
            ],
            [0.045, 0.036, 0.019, 0.01],
            s,
        )
        insect_leg(
            a,
            [
                (-0.10, 0.15, 0.43),
                (-0.29, 0.31, 0.3),
                (-0.18, 0.43, 0.028),
                (-0.34, 0.49, 0.014),
            ],
            [0.046, 0.036, 0.018, 0.008],
            s,
        )
        # Long raised femur and spined shin return to the rear tarsus.
        a.rings(
            "emerald",
            sided(
                [
                    (0.01, 0.16, 0.42),
                    (0.18, 0.24, 0.54),
                    (0.48, 0.27, 0.81),
                    (0.63, 0.31, 0.92),
                ],
                s,
            ),
            [0.06, 0.095, 0.065, 0.03],
            [0.06, 0.115, 0.08, 0.036],
            9,
        )
        insect_leg(
            a,
            [
                (0.63, 0.31, 0.92),
                (0.80, 0.37, 0.52),
                (1.02, 0.42, 0.057),
                (0.79, 0.45, 0.022),
            ],
            [0.041, 0.025, 0.020, 0.009],
            s,
        )
        for k in range(4):
            t = (k + 1) / 6
            x, z = 0.66 + 0.35 * t, 0.87 - 0.75 * t
            insect_leg(
                a,
                [(x, 0.34 + t * 0.09, z), (x + 0.055, 0.36 + t * 0.09, z + 0.032)],
                [0.011, 0.001],
                s,
            )
        insect_leg(
            a,
            [
                (-0.75, 0.09, 0.71),
                (-0.96, 0.12, 0.89),
                (-1.22, 0.20, 1.01),
                (-1.44, 0.28, 1.02),
            ],
            [0.018, 0.012, 0.007, 0.002],
            s,
        )
    a.eyes(-0.706, 0.182, 0.667, 0.087)


def crab(a):
    a.profile(
        "coral",
        [
            (-0.40, 0.26, 0.18, 0.4),
            (-0.29, 0.49, 0.14, 0.5),
            (-0.07, 0.61, 0.12, 0.55),
            (0.18, 0.55, 0.10, 0.48),
            (0.38, 0.31, 0.14, 0.37),
            (0.42, 0.17, 0.21, 0.29),
        ],
        16,
    )
    for s in (-1, 1):
        for i in range(4):
            x = -0.15 + i * 0.13
            insect_leg(
                a,
                [
                    (x, 0.42, 0.26),
                    (x + 0.07 + i * 0.08, 0.72 - i * 0.038, 0.35),
                    (x + 0.115 + i * 0.09, 0.91 - i * 0.043, 0.25),
                    (x + 0.10 + i * 0.115, 1.02 - i * 0.05, 0.012),
                ],
                [0.078, 0.062, 0.034, 0.009],
                s,
                "coral",
            )
        insect_leg(
            a,
            [(-0.18, 0.36, 0.25), (-0.31, 0.63, 0.26), (-0.57, 0.74, 0.37)],
            [0.092, 0.1, 0.092],
            s,
            "coral",
        )
        a.oval("coral", (-0.64, s * 0.72, 0.42), (0.155, 0.119, 0.13), 10, 5, -0.035)
        for z, dz, paint in [(0.46, 0.17, "coral"), (0.39, 0.035, "ivory")]:
            insect_leg(
                a,
                [(-0.70, 0.73, z), (-0.83, 0.73, z + dz * 0.80), (-0.91, 0.68, z + dz)],
                [0.072, 0.044, 0.008],
                s,
                paint,
            )
        insect_leg(
            a, [(-0.3, 0.20, 0.38), (-0.40, 0.23, 0.58)], [0.052, 0.036], s, "coral"
        )
        for j in range(4):
            a.oval(
                "ivory",
                (-0.24 + j * 0.13, s * (0.45 + 0.07 * sin(j)), 0.395),
                (0.024, 0.017, 0.015),
                6,
                3,
            )
    a.eyes(-0.407, 0.231, 0.595, 0.060)


def membrane(a, i, side):
    # Loft across the painted leading/trailing edges and fold the membrane in 3D.
    alpha = np.asarray(flight_membranes()[i])[:, :, 3]
    rows, cols = alpha.shape
    dragon = i >= 2
    fore = i % 2 == 0
    points = []
    uv = []
    faces = []
    for col, u in enumerate(np.linspace(0.006, 0.994, 31)):
        occupied = np.flatnonzero(alpha[:, round((cols - 1) * u)] > 80)
        lo, hi = (
            (occupied[0], occupied[-1]) if len(occupied) else (rows * 0.5, rows * 0.5)
        )
        for j, t in enumerate((0, 0.35, 0.75, 1.0)):
            v = (lo + (hi - lo) * t) / (rows - 1)
            if dragon:
                z = 0.47 + 0.12 * u + 0.038 * sin(u * 3.14) * sin(t * 3.14)
                x = (
                    (-0.47 - 0.16 * u + 0.26 * (v - 0.69))
                    if fore
                    else (-0.24 + 0.22 * u + 0.32 * (v - 0.50))
                )
                y = 0.045 + (1.28 if fore else 1.16) * u
            else:
                z = (
                    0.31
                    + (0.66 if fore else 0.41) * u
                    + 0.062 * sin(u * 3.14) * sin(t * 3.14)
                )
                x = (
                    (-0.21 - 0.37 * u + 0.65 * (v - 0.72))
                    if fore
                    else (0.0 + 0.32 * u + 0.60 * (v - 0.38))
                )
                y = 0.035 + (1.18 if fore else 0.83) * u
            uv.append((u, v))
            points.append((x, side * y, z))
            if col and j:
                n = len(points) - 1
                faces.extend([(n - 5, n - 4, n), (n - 5, n, n - 1)])
    if side < 0:
        faces = [(a, c, b) for a, b, c in faces]
    a.surface("flight" + str(i), points, faces, uv)


def wings(a, dragon):
    if dragon:
        a.profile(
            "jade",
            [
                (-0.79, 0.107, 0.28, 0.48),
                (-0.64, 0.14, 0.26, 0.55),
                (-0.47, 0.15, 0.25, 0.53),
                (-0.26, 0.11, 0.30, 0.48),
                (0.16, 0.072, 0.32, 0.45),
                (0.64, 0.049, 0.31, 0.40),
                (1.05, 0.02, 0.30, 0.35),
            ],
        )
        for k in range(6):
            x = -0.18 + k * 0.18
            r = 0.084 - k * 0.007
            a.oval(
                "teal", (x, 0, 0.395 - 0.009 * k), (0.078, r * 1.19, r * 1.18), 10, 5
            )
        a.eyes(-0.73, 0.10, 0.43, 0.104)
    else:
        a.oval("charcoal", (0, 0, 0.23), (0.43, 0.068, 0.071), 10, 6, -0.04)
        a.oval("umber", (-0.20, 0, 0.27), (0.17, 0.097, 0.1))
        a.eyes(-0.368, 0.055, 0.30, 0.055)
    for s in (-1, 1):
        for i in (2, 3) if dragon else (1, 0):
            membrane(a, i, s)
        if not dragon:
            insect_leg(
                a,
                [(-0.34, 0.024, 0.29), (-0.48, 0.09, 0.46), (-0.56, 0.16, 0.57)],
                [0.015, 0.011, 0.006],
                s,
            )
            a.oval("gold", (-0.57, s * 0.16, 0.57), (0.029, 0.019, 0.023), 6, 3)
        for i in range(3):
            insect_leg(
                a,
                [
                    (-0.32 + i * 0.09, 0.045, 0.31),
                    (-0.38 + i * 0.10, 0.14, 0.15),
                    (-0.41 + i * 0.12, 0.20, 0.045),
                ],
                [0.019, 0.013, 0.005],
                s,
            )


def colony(a):
    # The nest hangs by a paper pedicel. Circling wasps share the same pivot.
    # The opening turns towards the trail. Its inner paper wall runs back into
    # a dark end cap, and every lip shares its ring with the following layer.
    levels = [
        (0.17, 0.12, -0.30, -0.91),
        (0.20, 0.16, -0.29, -0.86),
        (0.26, 0.23, -0.23, -0.6),
        (0.38, 0.38, -0.11, -0.32),
        (0.53, 0.49, -0.04, -0.12),
        (0.68, 0.50, 0, 0),
        (0.80, 0.47, 0, 0),
        (0.92, 0.38, 0, 0),
        (1.02, 0.25, 0, 0),
        (1.12, 0.06, 0, 0),
        (1.21, 0.035, 0, 0),
    ]

    def ring(z, r, y, tilt, phase):
        out = []
        for j in range(23):
            u = tau * j / 22
            rad = r * (1 + 0.035 * sin(3 * u + phase) + 0.016 * cos(6 * u - phase))
            out.append(
                (
                    rad * cos(u),
                    y + rad * sin(u) * cos(tilt),
                    z + rad * sin(u) * sin(tilt) + 0.011 * sin(4 * u + phase),
                )
            )
        return out

    def strip(tex, bottom, top, v, w):
        p = bottom + top
        uv = [(j / 22, t) for t in (v, w) for j in range(23)]
        f = [
            tri for j in range(22) for tri in [(j, j + 1, j + 24), (j, j + 24, j + 23)]
        ]
        a.surface(tex, p, f, uv)

    prev = ring(0.22, 0.012, -0.05, -0.91, 0)
    strip("charcoal", prev, ring(0.19, 0.077, -0.205, -0.91, 0), 0, 0.4)
    prev = ring(0.19, 0.077, -0.205, -0.91, 0)
    for i, (z, r, y, tilt) in enumerate(levels):
        lip = ring(z, r, y, tilt, i * 0.66)
        strip("paper", prev, lip, max(0, (i - 0.8) / 10), i / 10)
        prev = ring(z + 0.012, r * 0.952, y, tilt, i * 0.66)
        strip("paper", lip, prev, i / 10, min(1, (i + 0.22) / 10))
    strip("paper", prev, ring(1.215, 0.002, 0, 0, 0), 0.97, 1)
    for x, y, z in [
        (-0.63, -0.4, 0.42),
        (0.54, -0.39, 0.62),
        (-0.35, 0.40, 0.87),
        (0.38, -0.56, 0.21),
    ]:
        a.oval("wasp", (x + 0.018, y, z - 0.005), (0.082, 0.035, 0.039), 8, 5, -0.010)
        a.oval("chestnut", (x - 0.055, y, z + 0.014), (0.041, 0.030, 0.032), 7, 4)
        a.oval("ink", (x - 0.101, y, z + 0.021), (0.031, 0.030, 0.027), 7, 4)
        for s in (-1, 1):
            a.plate(
                "glass",
                [
                    (x - 0.035, y, z + 0.02),
                    (x + 0.018, y + s * 0.073, z + 0.08),
                    (x + 0.09, y + s * 0.115, z + 0.095),
                    (x + 0.085, y + s * 0.077, z + 0.059),
                ],
                (x + 0.032, y + s * 0.055, z + 0.061),
            )
            a.tube(
                "ink",
                [
                    (x - 0.101, y + s * 0.01, z + 0.01),
                    (x - 0.14, y + s * 0.044, z + 0.042),
                ],
                [0.007, 0.001],
                4,
            )


def invertebrate(a, name):
    if name == "dew_beetle":
        beetle(a)
    elif name == "meadow_hopper":
        hopper(a)
    elif name == "tide_crab":
        crab(a)
    elif name == "wild_wasp_hive":
        colony(a)
    else:
        wings(a, name == "reed_dragonfly")
    scale = {
        "dew_beetle": 0.080,
        "meadow_hopper": 0.089,
        "tide_crab": 0.18,
        "sun_butterfly": 0.10,
        "reed_dragonfly": 0.105,
        "wild_wasp_hive": 0.62,
    }[name]
    for _, p, _, _, _ in a.parts:
        p *= scale

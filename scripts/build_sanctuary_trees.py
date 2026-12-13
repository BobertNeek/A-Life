"""Species-specific growth forms and the accessible mother oak root vault."""

from math import cos, pi, sin, tau

import numpy as np
from build_sanctuary_pack import SPECIES, UP, direction, unit


def roots(m, origin, r, bark, count=7, reach=1.0):
    x, y, _ = origin
    for k in range(count):
        a = tau * (k + m.rng.uniform(-0.25, 0.25)) / count
        v = direction(a)
        side = direction(a + m.rng.uniform(-0.38, 0.38))
        length = reach * m.rng.uniform(0.68, 1.19)
        pts = [
            np.array([x, y, 0.92 * r]),
            np.array([x, y, 0.45 * r]) + v * 0.75 * r,
            np.array([x, y, 0.12 * r]) + v * 1.65 * r * length,
            np.array([x, y, 0.008]) + side * 2.6 * r * length,
        ]
        m.tube(pts, [0.59 * r, 0.49 * r, 0.28 * r, 0.024], bark, 8)
        if bark == "Oak" and k % 2 == 0:
            m.tube(
                [pts[1] + UP * 0.28 * r, pts[2] + UP * 0.19 * r, pts[3]],
                [0.22 * r, 0.14 * r, 0.01],
                "Moss",
                6,
            )


def spray_mass(m, center, r, species, stretch=(1.0, 1.0, 0.72), density=1):
    """Layer twigs through a branch-tip volume, with smaller leaves on its rim."""
    m.role = "Canopy"
    count = round(24 * density)
    for j in range(count):
        az = m.rng.uniform(0, tau)
        ray = direction(az)
        spread = m.rng.random() ** 0.47
        offset = ray * spread + UP * (
            m.rng.uniform(-0.58, 0.64) * (1.1 - 0.46 * spread)
        )
        base = center + r * offset * np.asarray(stretch)
        rise = m.rng.uniform(-0.42, 0.92)
        axis = (ray * 0.88 + UP * rise) * r * m.rng.uniform(0.76, 1.32)
        cross = unit(np.cross(unit(axis), UP) + UP * m.rng.uniform(-0.95, 0.95))
        light = m.rng.uniform(0.71, 0.99) * (0.93 + 0.07 * offset[2])
        m.spray(
            species,
            base,
            axis,
            cross,
            r * m.rng.uniform(0.90, 1.53),
            (light, min(1, light + 0.035), light * m.rng.uniform(0.83, 1.0)),
            r * 0.13,
        )
    m.role = "Wood"


BEND_CUT = 0.26
THICK_LIMB = 0.20


def bough(m, points, radii, bark, sides):
    """Round the bends of the near mesh, keeping both attachment points."""
    if m.detail == 0:
        # Cut each corner in position and radius together. The central
        # sample follows a quadratic arc through the two cut points.
        knots = np.column_stack((points, radii))
        center = knots[1:-1]
        start = center + BEND_CUT * (knots[:-2] - center)
        end = center + BEND_CUT * (knots[2:] - center)
        if radii[0] >= THICK_LIMB:
            middle = (start + end) * 0.25 + center * 0.5
            bends = (start, middle, end)
        else:
            bends = (start, end)
        curve = np.stack(bends, axis=1).reshape(-1, 4)
        path = np.vstack((knots[0], curve, knots[-1]))
        points, radii = path[:, :3], path[:, 3]
    m.tube(points, radii, bark, sides, limb=True)


def broadleaf(
    m,
    species,
    height,
    radius,
    spread,
    trunks,
    limbs,
    style,
    origin=(0.0, 0.0, 0.0),
):
    rng = m.rng
    bark = {
        "birch": "Birch",
        "oak": "Oak",
        "fig": "Orchard",
        "maple": "Oak",
    }.get(style, "Orchard")
    base = np.asarray(origin)
    fruit = []
    for stem in range(trunks):
        yaw = stem * tau / trunks + 0.3
        offset = (
            direction(yaw)
            * radius
            * ((2.95 if style == "birch" else 0.78) if trunks > 1 else 0)
        )
        start = base + offset
        tilt = (
            direction(yaw + rng.uniform(-0.4, 0.4))
            * height
            * ({"birch": 0.23, "fig": 0.27, "peach": 0.19}.get(style, 0.10))
        )
        h = height * (1 - 0.11 * (stem % 3))
        br = radius * (0.76 if trunks > 1 else 1)
        roots(m, start, br, bark, 5 if trunks > 1 else 8, 1.5)
        spine = [
            start
            + UP * h * t
            + tilt * t**1.2
            + direction(yaw + 1.8)
            * sin(t * 4.1)
            * h
            * (0.058 if style == "fig" else 0.025)
            for t in (0, 0.12, 0.32, 0.54, 0.75, 0.90)
        ]
        m.role = "Wood"
        m.tube(
            spine,
            [br * 1.45, br, br * 0.79, br * 0.57, br * 0.32, br * 0.09],
            bark,
            12,
        )
        for k in range(limbs):
            q = (k + rng.uniform(0.08, 0.65)) / limbs
            t = 0.23 + 0.60 * q
            origin3 = np.array(
                [
                    np.interp(
                        t, [0, 0.12, 0.32, 0.54, 0.75, 0.90], np.array(spine)[:, dim]
                    )
                    for dim in range(3)
                ]
            )
            a = yaw + k * 2.39996 + rng.uniform(-0.36, 0.36)
            v = direction(a)
            cross = direction(a + pi / 2)
            reach = (
                spread
                * (0.48 + 0.57 * sin(pi * (q * 0.79 + 0.13)))
                * (1 - 0.31 * q)
                * rng.uniform(0.81, 1.14)
            )
            gain = h * (0.16 + 0.14 * (1 - q)) * rng.uniform(0.80, 1.19)
            if style == "maple":
                gain *= 1.23
                reach *= 1 - 0.30 * q
            if style in ("oak", "fig"):
                gain *= 0.70
            if style == "birch":
                gain *= 0.53
            crook = rng.uniform(-0.24, 0.24)
            pts = [
                origin3,
                origin3 + v * reach * 0.29 + UP * gain * 0.37 + cross * reach * crook,
                origin3
                + v * reach * 0.68
                + UP * gain * 0.57
                - cross * reach * crook * 0.38,
                origin3 + v * reach + UP * gain,
            ]
            limb_radius = br * (0.68 - 0.32 * q)
            # The last shoot continues the main bough. Reserve the former
            # tube's random phase so foliage and fruit stay put at every LOD.
            rng.uniform(0, tau)
            n = 4 if style in ("oak", "fig") else 3
            mass = spread * {
                "maple": 0.206,
                "fig": 0.213,
                "birch": 0.185,
                "peach": 0.235,
                "pear": 0.21,
            }.get(style, 0.24)
            for j in range(n):
                f = (j + 0.3) / n
                source = pts[1] * (1 - f) + pts[2] * f if j < n - 1 else pts[3]
                sign = (-1) ** j
                tip = (
                    source
                    + v * reach * rng.uniform(0.13, 0.33)
                    + cross * reach * sign * rng.uniform(0.17, 0.45)
                    + UP * gain * rng.uniform(0.24, 0.67)
                )
                elbow = (
                    source * 0.58
                    + tip * 0.42
                    + UP * (0.18 if style != "birch" else 0.32)
                )
                end_radius = min(0.014, limb_radius * 0.10)
                if j == n - 1:
                    path = pts + [elbow, tip]
                    widths = [limb_radius * s for s in (1, 0.74, 0.51, 0.32, 0.19)]
                    widths.append(end_radius)
                    if m.detail == 1:
                        # Bridge straight to the tip. Four-sided rings can
                        # fold over one another at the tightest elbows.
                        del path[-2], widths[-2]
                    elif m.detail == 2:
                        # The last two knots are buried in the distant crown.
                        path, widths = pts, widths[:4]
                    bough(m, path, widths, bark, 8)
                else:
                    root = source
                    if m.detail == 0 and f < BEND_CUT:
                        # Follow the rounded inner bend without moving the
                        # endpoint used by the seeded foliage generator.
                        # At the knot the chord midpoint is half a cut
                        # from the corner, the quadratic sample half that.
                        factor = 0.25 if limb_radius >= THICK_LIMB else 0.5
                        root = source + (pts[0] - 2 * pts[1] + pts[2]) * (
                            factor * (BEND_CUT - f)
                        )
                    bough(
                        m,
                        [root, elbow, tip],
                        [limb_radius * 0.36, limb_radius * 0.19, end_radius],
                        bark,
                        6,
                    )
                spray_mass(
                    m,
                    tip,
                    mass * rng.uniform(0.80, 1.16),
                    species,
                    (1.0, 1.0, 0.98 if style == "maple" else 0.64),
                )
                if style in ("pear", "fig", "peach") and rng.random() < 0.7:
                    fruit.append((tip, v, mass))
                if style == "birch":
                    axis = v * 0.20 + cross * sign * 0.38 - UP * 0.84
                    m.spray(
                        species,
                        tip,
                        axis * mass * 1.65,
                        cross,
                        mass,
                        (0.91, 0.94, 0.78),
                    )
            spray_mass(m, pts[3], mass * 0.92, species)
        spray_mass(
            m,
            spine[-1] + UP * h * 0.046,
            spread * 0.26,
            species,
            stretch=(1, 1, 1),
        )
    for k, (tip, v, mass) in enumerate(fruit):
        mat = {"pear": "AmberPear", "peach": "Peach", "fig": "Fig"}[style]
        for j in range(2 if k % 3 == 0 else 1):
            p = tip + v * (0.19 + j * 0.20) * mass - UP * (0.31 + 0.15 * j) * mass
            rr = {"pear": 0.143, "peach": 0.138, "fig": 0.109}[style] * rng.uniform(
                0.86, 1.16
            )
            m.role = "Wood"
            m.tube([tip, p, p - UP * 0.065], [0.023, 0.017, 0.009], bark, 5)
            color = (0.99, rng.uniform(0.85, 1.0), 0.94)
            center = p - UP * (0.064 + rr)
            m.role = "Fruit"
            start = len(m.parts[m.role, mat][-1]) * 3 if m.detail < 2 else 0
            m.ellipsoid(
                center,
                np.array([rr, rr * 0.95, rr * (1.32 if style != "peach" else 0.98)]),
                mat,
                color,
                style != "peach",
            )
            m.fruit_slots.append(
                {
                    "name": f"Fruit_{k:02}_{j}",
                    "position": [center[0], center[2], -center[1]],
                    "firstIndex": start,
                    "indexCount": len(m.parts[m.role, mat][-1]) * 3 - start
                    if m.detail < 2
                    else 0,
                }
            )
    m.role = "Wood"


def pine(m):
    rng = m.rng
    H = 13.3
    bark = "Oak"
    s = SPECIES[4]
    roots(m, (0, 0, 0), 0.47, bark, 8, 1.4)
    m.tube(
        [
            (0, 0, 0),
            (0.04, 0.05, 1),
            (-0.08, 0.09, 4),
            (0.08, 0.02, 8),
            (0.36, -0.15, 11),
            (0.56, -0.26, H),
        ],
        [0.66, 0.43, 0.34, 0.20, 0.13, 0.038],
        bark,
        9,
    )
    for level in range(11):
        t = level / 11
        z = 2.25 + level * 0.94
        count = 8 if level < 7 else 5
        for k in range(count):
            a = (k + rng.uniform(-0.24, 0.24)) * tau / count + level * 0.95
            v = direction(a)
            side = direction(a + pi / 2)
            reach = (
                (3.25 * (1 - t) ** 0.58 + 0.32)
                * rng.uniform(0.70, 1.15)
                * (1 + 0.18 * v[0])
            )
            base = np.array([0.51 * t**2, -0.21 * t, z + rng.uniform(-0.37, 0.30)])
            mid = base + v * 0.55 * reach - UP * 0.22
            end = base + v * reach + UP * (0.22 + 0.22 * t)
            m.tube(
                [base, mid, end],
                [0.12 * (1 - 0.64 * t), 0.071 * (1 - 0.4 * t), 0.014],
                bark,
                6,
            )
            m.role = "Canopy"
            for j in range(4):
                q = (j + 0.3) / (4)
                p = base + v * reach * q - UP * 0.22 * sin(pi * q)
                for sign in (-1, 1):
                    length = reach * (0.55 - 0.30 * q)
                    axis = (v * 0.49 + side * sign * 0.62 - UP * 0.31) * length
                    m.spray(
                        s,
                        p,
                        axis,
                        unit(np.cross(axis, UP) + UP * 0.19),
                        length * 0.98,
                        (rng.uniform(0.68, 0.90), 0.90, 0.84),
                        0.10,
                    )
            m.spray(
                s, mid, (end - mid) * 1.2, side, reach * 0.49, (0.86, 0.94, 0.83), 0.13
            )
            for sign in (-1, 1):
                base_tip = mid + side * sign * 0.19 * reach
                axis = v * reach * 0.48 + side * sign * reach * 0.22 - UP * reach * 0.34
                m.spray(s, base_tip, axis, side, reach * 0.54, (0.67, 0.84, 0.76), 0.14)
            m.role = "Wood"
    spray_mass(
        m,
        np.array([0.52, -0.26, 12.70]),
        0.57,
        s,
        stretch=(0.5, 0.5, 1),
        density=0.75,
    )


def willow(m):
    rng = m.rng
    s = SPECIES[7]
    bark = "Oak"
    roots(m, (0, 0, 0), 0.75, bark, 9, 1.6)
    m.tube(
        [
            (0, 0, 0),
            (-0.24, 0.13, 1.3),
            (0.21, 0.12, 3.1),
            (0.56, 0, 4.6),
            (0.83, 0.31, 6.0),
        ],
        [1.08, 0.72, 0.65, 0.44, 0.19],
        bark,
        11,
    )
    for k in range(16):
        a = k * 2.4
        v = direction(a)
        side = direction(a + pi / 2)
        r = rng.uniform(2.7, 4.9)
        base = np.array([0.2, 0.10, rng.uniform(2.5, 4.2)])
        top = base + v * (r * 0.72) + UP * rng.uniform(2.8, 4.2)
        end = top + v * r * 0.34 - UP * 0.65
        m.tube(
            [base, base + v * r * 0.27 + UP * 1.55, top, end],
            [0.32, 0.25, 0.12, 0.033],
            bark,
            8,
        )
        for j in (-1, 0, 1):
            tip = (
                top
                + side * j * r * 0.30
                + v * rng.uniform(0.32, 0.95)
                + UP * rng.uniform(-0.40, 0.28)
            )
            m.tube(
                [top, tip, (tip + end) / 2 + side * j * 0.69 - UP * 0.56],
                [0.11, 0.06, 0.021],
                bark,
                5,
            )
            spray_mass(m, tip, 0.80, s, stretch=(1.0, 1.0, 0.35), density=0.66)
            for n in range(9):
                az = rng.uniform(0, tau)
                dr = direction(az)
                p = tip + dr * rng.uniform(0.16, 0.88)
                length = min(p[2] - 0.55, rng.uniform(2.2, 5.15))
                m.role = "Canopy"
                for stage in range(3):
                    axis = v * (0.41 - 0.19 * stage) + dr * 0.24 - UP * length / 3
                    m.spray(
                        s,
                        p,
                        axis,
                        direction(az + 0.93),
                        (0.86 - 0.15 * stage),
                        (0.77 + 0.07 * stage, 0.94, 0.82),
                        0.045,
                    )
                    p = p + axis * 0.87
            m.role = "Wood"


def cypress(m):
    rng = m.rng
    bark = "Oak"
    s = SPECIES[8]
    roots(m, (0, 0, 0), 0.70, bark, 9, 1.7)
    spine = np.array(
        [
            (0, 0, 0),
            (-0.36, 0.12, 1.1),
            (-0.20, 0.16, 2.65),
            (0.95, 0.13, 4.1),
            (2.1, 0.24, 5.2),
            (3.95, 0.12, 6.05),
        ]
    )
    m.tube(spine, [0.90, 0.63, 0.51, 0.39, 0.26, 0.09], bark, 11)
    for k in range(13):
        f = k / 13
        p = spine[2] * (1 - f) + spine[4] * f
        dx = rng.uniform(1.9, 4.6) if k % 4 else -rng.uniform(0.75, 2.4)
        end = p + np.array([dx, rng.uniform(-2.25, 2.25), 1.05 + 1.60 * f])
        joint = p * 0.56 + end * 0.44 - UP * 0.30
        radius = 0.27 * (1 - 0.45 * f)
        bough(m, [p, joint, end], [radius, radius * 0.72, 0.085], bark, 8)
        for j in range(4):
            t = end + np.array(
                [
                    rng.uniform(-0.27, 1.33),
                    rng.uniform(-0.92, 0.92),
                    rng.uniform(0.12, 0.65),
                ]
            )
            # The shared limb reaches the fork once. Starting each shoot
            # back at the elbow laid four tubes on top of the same wood.
            m.tube([end, t], [0.061, 0.012], bark, 6, limb=True)
            spray_mass(
                m,
                t,
                0.85 * rng.uniform(0.79, 1.15),
                s,
                stretch=(1.5, 0.86, 0.26),
                density=0.90,
            )


def mother_vault(m):
    # Arched parallel inner and outer surfaces. The roots frame a free volume
    # 3.4 m across, 2.5 m high and 3.6 m deep, measured above the moss floor.
    m.role = "Root_vault"
    rng = m.rng
    steps = 20
    shells = []
    for outer in (False, True):
        rings = []
        for j, y in enumerate([-2.7, -1.95, -0.65, 0.85, 2.0, 2.75]):
            ring = []
            for k in range(steps + 1):
                a = pi * k / steps
                rx = 2.95 if not outer else 4.04 + 0.20 * sin(3 * a + 0.6 * j)
                rz = 3.60 if not outer else 5.40 + 0.36 * sin(2 * a + 0.7 * j)
                ring.append(
                    (
                        rx * cos(a) + 0.065 * sin(j + a),
                        y + 0.18 * cos(3 * a + 1.2 * j),
                        rz * sin(a),
                    )
                )
            if j:
                for k in range(steps):
                    q = [rings[-1][k], ring[k], ring[k + 1], rings[-1][k + 1]]
                    m.geom(
                        "Oak",
                        q,
                        [(0, 1, 2), (0, 2, 3)],
                        [
                            (k / 6, -j / 3),
                            (k / 6, (1 - j) / 3),
                            ((k + 1) / 6, (1 - j) / 3),
                            ((k + 1) / 6, -j / 3),
                        ],
                        (1, 0.94, 0.85) if outer else (0.53, 0.49, 0.42),
                    )
            rings.append(ring)
        shells.append(rings)
    for j in (0, -1):
        for k in range(steps):
            q = [
                shells[0][j][k],
                shells[0][j][k + 1],
                shells[1][j][k + 1],
                shells[1][j][k],
            ]
            m.geom(
                "Oak",
                q,
                [(0, 1, 2), (0, 2, 3)],
                [(k / 4, 0), ((k + 1) / 4, 0), ((k + 1) / 4, 0.8), (k / 4, 0.8)],
            )
    for k in range(steps):
        q = [(0, 2.81, 0.02), shells[0][-1][k], shells[0][-1][k + 1]]
        m.geom(
            "Oak",
            q,
            [(0, 1, 2)],
            [(p[0] * 0.34, -p[2] * 0.44) for p in q],
            (0.73, 0.68, 0.56),
        )
    # Carpet extends continuously into the feet and back of the root shell.
    rows = []
    for j, y in enumerate(np.linspace(-3.3, 2.94, 10)):
        row = []
        for i, x in enumerate(np.linspace(-3.12, 3.12, 13)):
            row.append(
                (
                    x,
                    y + 0.33 * cos(x * 1.72) * (1 - j / 9) ** 3,
                    0.056 + 0.028 * sin(x * 2.6 + y * 1.12),
                )
            )
        if j:
            for i in range(12):
                q = [rows[-1][i], rows[-1][i + 1], row[i + 1], row[i]]
                m.geom(
                    "Moss" if j > 1 or (i + j) % 4 else "Loam",
                    q,
                    [(0, 1, 2), (0, 2, 3)],
                    np.array(q)[:, :2] * 0.87,
                    (0.85, 0.88, 0.68),
                )
        if j == 0:
            for i in range(12):
                p, q = np.array(row[i]), np.array(row[i + 1])
                m.geom(
                    "Loam", [p, q, q - UP * 0.12, p - UP * 0.12], [(0, 1, 2), (0, 2, 3)]
                )
        rows.append(row)
    for side in (-1, 1):
        for j in range(7):
            y = -2.6 + j * 0.81
            x = side * (3.35 + rng.uniform(-0.20, 0.18))
            base = np.array([x, y, 0.10])
            dirn = unit(np.array([side, rng.uniform(-0.66, 0.68), 0]))
            toe = base + dirn * rng.uniform(2.0, 3.5)
            pts = [
                base - np.array([side * 0.45, 0, -3.45]),
                base + UP * 0.82,
                base + dirn * 1.26 + UP * 0.25,
                toe,
            ]
            m.tube(pts, [0.80, 0.72, 0.44, 0.085], "Oak", 10)
            m.tube(
                [pts[1] + UP * 0.51, pts[2] + UP * 0.33, toe + UP * 0.035],
                [0.30, 0.25, 0.046],
                "Moss",
                7,
            )
    for k in range(5):
        # Live bark rolls follow the archivolt, tapering naturally into the feet.
        line = []
        for a in np.linspace(0.08, pi - 0.08, 16):
            line.append(
                (
                    (3.10 + 0.12 * k) * cos(a),
                    -2.66 - 0.18 * cos(3 * a + k * 0.45),
                    (3.8 + 0.25 * k) * sin(a) + 0.08,
                )
            )
        m.tube(
            line,
            [0.11 + 0.06 * sin(pi * i / 15) for i in range(16)],
            "Oak" if k != 3 else "Moss",
            7,
        )


def mother_crown(m):
    rng = m.rng
    # Three old leaders twist out of the load-bearing arch. The low western
    # limbs grow almost horizontally before turning up into their own crowns.
    leaders = [
        (
            [
                (-3.10, -0.5, 1.96),
                (-2.48, -0.57, 4.4),
                (-1.3, -0.18, 5.7),
                (-2.4, 0.38, 7.7),
                (-4.7, 0.20, 8.55),
                (-6.35, -0.53, 8.3),
                (-7.85, -0.40, 9.26),
            ],
            [0.53, 1.27, 1.10, 0.85, 0.56, 0.36, 0.18],
        ),
        (
            [
                (3.13, -0.51, 1.95),
                (2.66, -0.36, 4.70),
                (1.43, 0.15, 6.1),
                (2.16, 0.26, 7.36),
                (3.8, 0.36, 8.77),
                (5.55, -0.58, 9.20),
                (6.43, -0.82, 10.55),
            ],
            [0.53, 1.21, 1.08, 0.82, 0.63, 0.40, 0.16],
        ),
        (
            [
                (-0.95, 1.02, 4.4),
                (0.27, 0.83, 5.71),
                (0.30, 1.12, 7.66),
                (-0.62, 1.04, 9.23),
                (0.43, 1.38, 10.55),
                (0.62, 1.05, 12.03),
                (-0.36, 1.39, 13.43),
            ],
            [1.45, 1.22, 0.92, 0.72, 0.53, 0.32, 0.15],
        ),
    ]
    for idx, (line, diam) in enumerate(leaders):
        m.role = "Wood"
        m.tube(line, diam, "Oak", 13, rugged=0.19)
        m.tube(
            [
                np.asarray(p) + [0, -r * 0.83, 0.05]
                for p, r in zip(line[1:6], diam[1:6])
            ],
            [r * 0.22 for r in diam[1:6]],
            "Moss",
            7,
        )
        line = np.array(line)
        for k in range(10):
            f = 0.12 + k * 0.51
            j = int(f) + 1
            t = f % 1
            start = line[j] * (1 - t) + line[j + 1] * t
            a = k * 2.4 + idx * 0.87
            v = direction(a)
            span = rng.uniform(1.72, 3.05) * (1.20 if idx == 0 else 1.0)
            knuckle = start + v * span * 0.52 + UP * rng.uniform(0.4, 1)
            end = start + v * span + UP * rng.uniform(1.30, 2.65)
            m.tube(
                [start, knuckle, end], [0.48 * (1 - 0.049 * k), 0.24, 0.093], "Oak", 8
            )
            for sign in (-1, 1):
                ray = direction(a + sign * 0.91)
                tip = end + ray * rng.uniform(0.75, 1.65) + UP * rng.uniform(0.34, 1.23)
                m.tube([knuckle, end, tip], [0.17, 0.13, 0.036], "Oak", 6)
                spray_mass(
                    m,
                    tip,
                    rng.uniform(1.09, 1.62),
                    "hearth_oak",
                    stretch=(1.1, 1.0, 0.65),
                )


def tree(m, name):
    if name == "ancient_mother_tree":
        mother_vault(m)
        mother_crown(m)
    elif name == "river_willow":
        willow(m)
    elif name == "highland_pine":
        pine(m)
    elif name == "coastal_cypress":
        cypress(m)
    else:
        forms = {
            "lantern_pear_tree": (5.4, 0.31, 2.08, 1, 10, "pear"),
            "hearth_oak": (8.4, 0.79, 3.95, 1, 12, "oak"),
            "autumn_maple": (8.6, 0.40, 3.06, 1, 12, "maple"),
            "silver_birch": (9.1, 0.21, 1.75, 3, 6, "birch"),
            "sun_fig_tree": (4.0, 0.54, 2.05, 3, 5, "fig"),
            "golden_peach_tree": (3.8, 0.28, 1.32, 3, 4, "peach"),
        }
        broadleaf(m, name, *forms[name])

"""The mother oak's folded trunk, open den and root apron. Z is up."""

from itertools import pairwise
from math import cos, pi, sin

import numpy as np


def surface(m, material, rows, *, cap=False):
    """Join (point, UV, tint) sections with shared vertices for smooth light."""
    stride = len(rows[0])
    points, uv, color = zip(*(v for row in rows for v in row))
    faces = []
    for j in range(len(rows) - 1):
        for k in range(stride - 1):
            i = j * stride + k
            faces.extend(((i, i + 1, i + stride), (i + 1, i + stride + 1, i + stride)))
    if cap:
        # The last arch has shrunk to a small semicircle at the foot of
        # the rear wall. Close it in the same winding as the side walls.
        start = (len(rows) - 1) * stride
        centre = len(points)
        base = np.mean([points[start], points[-1]], axis=0)
        points = (*points, base)
        uv = (*uv, np.mean(uv[start:], axis=0))
        color = (*color, np.mean(color[start:], axis=0))
        faces.extend((centre, start + k, start + k + 1) for k in range(stride - 1))
    m.geom(material, points, faces, uv, color)


def arch(a, y, outer):
    # Asymmetric cambium, with a deeper fold on the western shoulder.
    curl = 0.13 * sin(5 * a + 0.65 * y) + 0.07 * sin(9 * a - 0.47 * y)
    furrow = 0.048 * sin(19 * a + 0.73 * y + 2.1 * curl)
    r = curl + furrow
    x = (2.82 + 1.24 * outer + r) * cos(a) + 0.16 * sin(a * 2 + 0.9 * y)
    z = (3.86 + 1.48 * outer + r + 0.27 * cos(3 * a + 0.54)) * sin(a)
    return np.array([x, y, z - 0.09])


def shell(m):
    n = (72, 42, 26)[m.detail]
    depth = (20, 11, 6)[m.detail]
    angles = np.linspace(0, pi, n + 1)
    for outer in (True, False):
        # Fold the bark down over the entrance, then curl the paler lining
        # out to meet it. Both halves share the exact same rolled edge.
        material = "Oak" if outer else "Heartwood"
        sections = []
        for t in np.linspace(0, 1, depth + 1):
            y = -2.57 + 4.25 * t
            ring = []
            for a in angles:
                p = arch(a, y, outer)
                p[1] += (1 - t) ** 3 * (0.23 * sin(3 * a) + 0.12 * cos(7 * a))
                ring.append(p)
            sections.append(np.array(ring))
        # Round the back of the room into the trunk beyond the usable floor.
        for b in np.linspace(0, pi / 2 - 0.09, depth // 2 + 2)[1:]:
            p = sections[depth].copy()
            p[:, [0, 2]] *= cos(b)
            p[:, 1] += (2.22 if outer else 1.42) * sin(b)
            sections.append(p)
        lip = sections[0].copy()
        for t in np.linspace(0, 1, (9, 6, 4)[m.detail])[1:]:
            for i, a in enumerate(angles):
                f = 0.59 + (float(outer) - 0.59) * cos(t * pi * 0.5)
                lip[i] = arch(a, -2.57, f)
                lip[i, 1] += (
                    0.23 * sin(3 * a) + 0.12 * cos(7 * a) - 0.51 * sin(t * pi * 0.5)
                )
            sections.insert(0, lip.copy())
        rows = []
        for j, section in enumerate(sections):
            row = []
            for a, (x, y, z) in zip(angles, section):
                groove = sin(19 * a + 0.73 * y + 0.27 * sin(5 * a + y))
                warm = 0.84 + 0.13 * groove + 0.07 * sin(a * 7 + y)
                contact = 0.24 + 0.76 * min(1.0, max(0.0, z * 1.6))
                if outer:
                    tint = np.array([1.0, 0.94, 0.84]) * warm
                    uv = (
                        a * 2.15 + 0.13 * sin(y + a * 4),
                        -0.49 * y + 0.92 * j / depth,
                    )
                else:
                    # Let the grain follow the lip, then spiral into the bowl.
                    u = 0.46 * y + 0.12 * sin(a * 4 - y) - 0.27 * cos(2 * a)
                    v = a * 1.54 + 0.085 * sin(y * 2 + 3 * a)
                    # Scale by the actual surface depth so that grain stays in
                    # place across LOD changes and rolls into the hollow.
                    along = j / depth
                    uv = (u + 0.22 * x + 0.72 * along, v - 0.23 * z)
                    glow = 0.97 - 0.30 * (1.0 + sin(2.7 * a + y)) * min(
                        1.0, max(0.0, 0.35 * y + 0.92)
                    )
                    # The upper recess sees less of the opening. Darken the
                    # ceiling and hollows, leaving the exposed lip brighter.
                    inside = np.clip((y + 2.55) / 1.1, 0.0, 1.0)
                    shelter = 1.0 - inside * (0.16 + 0.53 * sin(a) ** 4)
                    fold = 0.75 + 0.25 * sin(9 * a - 0.47 * y)
                    edge = np.clip((-y - 2.22) * 1.4, 0.0, 1.0)
                    tint = np.array([1.0, 0.89, 0.71]) * warm * glow * shelter * fold
                    tint += edge * np.array([0.32, 0.23, 0.11])
                row.append(((x, y, z), uv, tint * contact))
            rows.append(row[::-1] if outer else row)
        surface(m, material, rows, cap=True)


def litter(m, rows):
    # Use the actual moss triangles so a curled leaf rests on the carpet
    # even at the changing grade of the entrance.
    rng = np.random.default_rng(807)
    for lo, hi in pairwise(rows):
        for i in range(1, len(lo) - 2):
            p, q, r = (np.array(v[0]) for v in (lo[i], lo[i + 1], hi[i]))
            x, y, _ = p
            density = 0.61 if abs(x) > 1.4 or y > 1.68 else 0.08
            if rng.random() >= density or y < -3.75:
                continue
            u, v = q - p, r - p
            u /= np.linalg.norm(u)
            v /= np.linalg.norm(v)
            at = (p + q + r) / 3 + np.array([0.0, 0.0, 0.004])
            a = rng.uniform(-pi, pi)
            length = rng.uniform(0.045, 0.112)
            along = length * (u * cos(a) + v * sin(a))
            across = 0.48 * length * (-u * sin(a) + v * cos(a))
            shade = rng.uniform(0.38, 0.93)
            leaf = []
            for f, w in (
                (-0.84, 0.055),
                (-0.48, 0.82),
                (-0.28, 0.47),
                (0.12, 1.0),
                (0.39, 0.52),
                (0.66, 0.59),
                (1.0, 0.03),
            ):
                spine = at + along * f + 0.13 * across * f**2
                color = shade * np.array([0.87, 0.21 + 0.14 * f, 0.024])
                leaf.append(
                    [
                        (
                            spine + across * w * s + (0, 0, 0.004 * (abs(s) + f * f)),
                            (f, s),
                            color * (1 - 0.28 * abs(s)),
                        )
                        for s in (-1, 0, 1)
                    ]
                )
            surface(m, "Polypore", leaf[::-1])


def floor(m):
    rows = []
    n = (24, 14, 9)[m.detail]
    for t in np.linspace(0, 1, n + 1):
        row = []
        for x in np.linspace(-3.19, 3.19, n + 1):
            y = (
                -4.26
                + 7.48 * t
                + (0.37 * cos(2.3 * x) + 0.24 * sin(3.65 * x)) * (1 - t) ** 4
            )
            bed = 0.083 + 0.009 * sin(x * 3.1 + y) + 0.007 * sin(5 * y - x * 3)
            shade = np.clip(
                (1.0 - (abs(x) / 3.4) ** 2 - (max(0.0, y) / 3.3) ** 2), 0.09, 1.0
            )
            worn = 0.5 + 0.35 * cos(1.7 * x + 0.54 * y) + 0.15 * sin(4 * y - 3 * x)
            color = np.array([0.95, 1.0 - 0.35 * worn, 0.62]) * shade
            row.append(
                ((x, y, bed - 0.23 * (1 - t) ** 26), (x * 0.68, y * 0.68), color)
            )
        rows.append(row)
    surface(m, "Moss", rows)
    if m.detail == 0:
        litter(m, rows)


def root_flare(m):
    # Each buttress begins inside the trunk and bends out into a long toe.
    # Staggering the front pair keeps the centre of the den open.
    for side in (-1, 1):
        for j in range(6):
            y = -2.34 + 0.99 * j
            outward = (1.3 + 0.4 * side, 2.7, 3.35, 2.6, 2.93, 2.11)[j]
            reach = (-3.54, -1.64, -0.47, 0.68, 1.58, 2.33)[j]
            pts, widths = [], []
            phase = 1.8 * j + side
            for t in np.linspace(0, 1, (14, 10, 7)[m.detail]):
                x = 3.24 + 1.45 * t + outward * t**3 + 0.12 * sin(5 * t + phase)
                z = 4.24 * (1 - t) ** 2.78 + 0.23 * (1 - t) - 0.095
                pts.append(
                    np.array(
                        [side * x, y + reach * t * t + 0.16 * sin(7 * t + phase), z]
                    )
                )
                widths.append(0.06 + 0.76 * sin(pi * (t**0.77)) ** 1.4)
            m.tube(pts, widths, "Oak", 13, rugged=0.17, limb=True)
            # Follow the upper shoulder with irregular cushions of moss.
            for i in range(4, len(pts) - 1, 2):
                c = pts[i] + (pts[i + 1] - pts[i]) * 0.27
                c += widths[i] * np.array([0.33 * side, -0.22, 0.53])
                r = widths[i] * (0.45 + 0.11 * sin(i + phase))
                if r > 0.12:
                    m.ellipsoid(c, (r, 1.25 * r, 0.64 * r), "Moss", (0.87, 0.97, 0.68))

    # The thickest fibres curl around the opening. Bury both ends below
    # the earth so no polygonal branch caps face the player.
    for i in range(4):
        path, radii = [], []
        for a in np.linspace(-0.08, pi + 0.08, (46, 28, 16)[m.detail]):
            p = arch(a, -2.57, 0.22 + i * 0.21 + 0.07 * sin(4 * a + i))
            p[1] -= 0.35 + 0.16 * cos(4 * a + 1.7 * i) - 0.16 * sin(3 * a)
            path.append(p)
            radii.append(0.18 + 0.078 * sin(5 * a + i) + 0.043 * sin(9 * a - 2 * i))
        m.tube(path, radii, "Heartwood" if i == 0 else "Oak", 10, rugged=0.13)
    for side in (-1, 1):
        for y in (-1.54, 0.37, 1.5):
            path, radii = [], []
            for t in np.linspace(0, 1, (17, 11, 7)[m.detail]):
                a = 1.38 * t - 0.15
                p = arch(a if side > 0 else pi - a, y + 0.34 * sin(t * 5 + y), 0.0)
                p[0] += side * (0.12 * t - 0.38 * (1 - t) ** 4)
                path.append(p)
                radii.append(0.055 + 0.30 * (1 - t) ** 1.4)
            m.tube(path, radii, "Heartwood", 10, (0.50, 0.39, 0.27), limb=True)


def brackets(m, center, width):
    # A shelf grows out of the bark. Its pale rolled edge separates the
    # overlapping caps in the shade without an emissive material.
    rows = []
    for r, z, shade in (
        (0.06, -0.16, (0.24, 0.10, 0.03)),
        (0.96, -0.13, (0.70, 0.44, 0.24)),
        (1.0, -0.046, (1.0, 0.78, 0.39)),
        (0.92, 0.02, (0.91, 0.47, 0.14)),
        (0.79, 0.05, (0.42, 0.14, 0.04)),
        (0.63, 0.13, (0.79, 0.30, 0.05)),
        (0.12, 0.22, (0.28, 0.065, 0.02)),
    ):
        row = []
        for a in np.linspace(-pi, 0.0, 19 if m.detail == 0 else 10):
            wiggle = 0.07 * sin(5 * a) + 0.039 * cos(11 * a)
            v = width * np.array(
                [
                    r * (1 + wiggle) * cos(a),
                    r * (1 + wiggle) * sin(a),
                    z + 0.58 * r * wiggle,
                ]
            )
            # Sink the back of each fan into the uneven bark while
            # leaving a thin, slightly tilted golden rim at the front.
            v[1] += 0.34 * (1.0 + sin(a) * r) ** 2
            v[2] += v[0] * 0.14 * sin(center[2] * 9.0)
            row.append((center + v, (a, r), np.array(shade) * (0.48 - 0.52 * sin(a))))
        rows.append(row)
    surface(m, "Polypore", rows)


def mother_vault(m):
    # Isolate the crown's established random sequence from all detail levels
    # of the new vault. The original buttresses used 14 five-draw roots
    # and five one-draw arch rolls before the first canopy branch.
    crown_rng = m.rng
    crown_rng.random(75)
    m.rng = np.random.default_rng(1857)
    m.role = "Root_vault"
    shell(m)
    floor(m)
    root_flare(m)
    if m.detail < 2:
        for x, y, z, w in (
            (3.22, -2.83, 1.18, 0.44),
            (3.35, -2.85, 1.01, 0.30),
            (3.23, -2.85, 1.62, 0.33),
            (3.05, -2.91, 1.81, 0.46),
            (2.85, -2.89, 2.12, 0.29),
            (3.32, -2.78, 1.40, 0.20),
            (-3.39, -2.72, 0.68, 0.28),
            (-3.52, -2.72, 0.53, 0.18),
        ):
            brackets(m, np.array([x, y - 0.08, z]), w * 1.21)
    m.rng = crown_rng

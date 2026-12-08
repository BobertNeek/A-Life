"""Bake the coat sheets in glTF UV space. Flow RG is signed unit (dU,dV)."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline

HERE = (
    Path(__file__).resolve().parents[1]
    / "crates/alife_game_app/assets/creatures/hearthling"
)
GROOM = HERE / "groom"
SIZE = 2048
CHART = {
    "head": (0, 0, 1024, 752),
    "body": (0, 752, 1024, 1504),
    "tail": (1024, 0, 2048, 600),
    "ear": (1024, 600, 1536, 1148),
    "earback": (1536, 600, 2048, 1148),
    "arm": (0, 1504, 512, 2048),
    "leg": (512, 1504, 1024, 2048),
    "claw": (1024, 1148, 1336, 1300),
    "pad": (1336, 1148, 1536, 1300),
    "nose": (1024, 1300, 1336, 1600),
    "eye": (1336, 1300, 2048, 2012),
    "brow": (1024, 1600, 1336, 1824),
    "lid": (1024, 1824, 1336, 2048),
}
PAD = 0.045


def uv_for(key, uv):
    x, y, r, b = CHART[key]
    if key in ("head", "body"):
        uv = np.array(uv, copy=True)
        uv[..., 1] = (
            uv[..., 1] * 0.76 if key == "head" else 0.64 + uv[..., 1] * 1.02
        ) / 1.67
        x, y, r, b = 0, 0, 1024, 1504
    return (np.clip(uv, -0.044, 1.044) * (1 - 2 * PAD) + PAD) * [
        (r - x) / SIZE,
        (b - y) / SIZE,
    ] + [x / SIZE, y / SIZE]


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * np.asarray(t)[..., None]


def body_pigment(x, y, z):
    # Espresso underfur wraps the belly and rises in a wide bib to the chin.
    width = 0.245 + 0.060 * np.exp(-(((y - 0.80) / 0.34) ** 2))
    bib = (1 - smooth(width * 0.65, width * 1.45, np.abs(x))) * smooth(-0.080, 0.135, z)
    bib = np.maximum(bib, 0.63 * (1 - smooth(0.44, 0.65, y)))
    # Copper shoulders shade into petrol on the flanks and a mulberry mantle.
    flank = smooth(0.05, 0.32, np.abs(x)) * (1 - smooth(0.055, 0.22, z))
    flank *= 1 - smooth(0.98, 1.32, y)
    mantle = (1 - smooth(-0.22, 0.035, z)) * smooth(0.60, 0.99, y)
    coat = mix([183.0, 89.0, 43.0], [87.0, 56.0, 83.0], 0.89 * mantle)
    coat = mix(coat, [43.0, 101.0, 104.0], 0.94 * flank)
    shoulder = (
        smooth(0.265, 0.39, np.abs(x))
        * smooth(0.68, 0.83, y)
        * (1 - smooth(1.03, 1.18, y))
    )
    mantle = 0.5 + 0.5 * np.tanh(5 * (0.06 - z) + 3 * (0.94 - y))
    coat = mix(
        coat, mix([43.0, 101.0, 105.0], [105.0, 54.0, 78.0], mantle), shoulder * 0.92
    )
    # A few amber follicles on each shoulder continue the tail's dappling.
    side = np.sign(x)
    for dx, cy, sy, cz in (
        (0.405, 0.980, 0.036, 0.031),
        (0.456, 0.895, 0.042, 0.066),
        (0.477, 0.830, 0.024, 0.080),
    ):
        r = (
            ((np.abs(x) - dx) / 0.075) ** 2
            + ((y - cy - 0.011 * side) / sy) ** 2
            + ((z - cz) / 0.11) ** 2
        )
        coat = mix(coat, [224.0, 155.0, 84.0], 0.88 * (1 - smooth(0.18, 1.28, r)))
    return mix(coat, [49.0, 39.0, 46.0], bib)


def dapples(angle, height, spots, grain):
    """Overlapping irregular islands of pigment in a seamless polar chart."""
    ink = np.zeros_like(angle)
    gold = np.zeros_like(angle)
    for i, (longitude, latitude, width, length) in enumerate(spots):
        dx = np.arctan2(np.sin(angle - longitude), np.cos(angle - longitude)) / width
        dy = (height - latitude) / length
        dx = dx + 0.39 * dy * np.sin(i + 0.5)
        r = dx * dx + dy * dy + 0.13 * np.sin(2.9 * dx + 1.7 * dy + i) + 0.36 * grain
        outer = 1 - smooth(0.63, 1.41, r)
        lit = (1 - smooth(0.24, 0.98, r)) * (0.70 + 0.30 * smooth(-0.65, 0.65, dx - dy))
        ink = np.maximum(ink, outer)
        gold = np.maximum(gold, lit)
    return ink, gold


def periodic_pelt(field):
    # Blend offset source neighborhoods at repeat edges while keeping every
    # strand pointed the same way. Mirroring makes pairs of conspicuous Vs.
    for axis in (0, 1):
        n = field.shape[axis]
        phase = (np.arange(n) + 0.5) / n
        edge = 1 - smooth(0, 0.14, np.minimum(phase, 1 - phase))
        edge = edge[:, None] if axis == 0 else edge[None, :]
        field = field * (1 - edge) + np.roll(field, n // 2, axis) * edge
    return field


def lock_samples():
    sheet = np.asarray(
        Image.open(GROOM / "red-panda-lock-study.jpg").convert("L"), float
    )
    fields = []
    for i in (0, 1, 2, 3, 5):
        x, y = i % 2 * 256, i // 2 * 256
        patch = np.log(sheet[y : y + 256, x : x + 256] / 255 + 0.08)
        fields.append(periodic_pelt(patch - nd.gaussian_filter(patch, 19)))
    return fields


def lock_sample(fields, i, u, v):
    return nd.map_coordinates(fields[i], [v * 256, u * 256], order=1, mode="grid-wrap")


def ear_furnishing(painting, u, v):
    # Correspondences follow the actual bowl's twelve sculpt perimeter controls.
    # They put the fine rooted fringe around the opening, including at distance.
    outline = np.array(
        [
            [0.28, 0.72],
            [0.24, 0.48],
            [0.33, 0.28],
            [0.51, 0.15],
            [0.71, 0.07],
            [0.81, 0.07],
            [0.89, 0.17],
            [0.90, 0.36],
            [0.84, 0.59],
            [0.73, 0.79],
            [0.59, 0.89],
            [0.42, 0.81],
        ]
    )
    curve = CubicSpline(
        np.arange(13), np.vstack((outline, outline[:1])), bc_type="periodic"
    )
    angle = ((np.arctan2(v - 0.5, u - 0.5) - 0.95 * np.pi) / (2 * np.pi)) % 1
    radius = np.minimum(1, np.hypot(v - 0.5, u - 0.5) / 0.49)
    center = np.array([0.62, 0.49])
    xy = center + (curve(angle * 12) - center) * radius[..., None]
    luminance = nd.map_coordinates(
        painting, [xy[:, :, 1] * 255, xy[:, :, 0] * 255], order=1, mode="nearest"
    )
    return mix([49.0, 36.0, 33.0], [251.0, 237.0, 216.0], smooth(0.20, 0.86, luminance))


def torso_atlas_weight(x, y, z):
    return np.maximum(
        smooth(0.94, 1.105, y),
        (1 - smooth(0.21, 0.30, np.abs(x))) * smooth(0.015, 0.12, z),
    )


def paint():
    GROOM.mkdir(exist_ok=True)
    locks_src = lock_samples()
    ear_study = (
        np.asarray(Image.open(GROOM / "red-panda-lock-study.jpg").convert("L"), float)[
            512:768, :256
        ]
        / 255
    )
    source = (
        np.asarray(Image.open(GROOM / "fox-pelt-study.jpg").convert("L"), float) / 255
    )
    log = np.log(source + 0.12)
    signal = (
        log
        - nd.gaussian_filter(log, 22)
        + 0.26 * (nd.gaussian_filter(log, 22) - log.mean())
    )
    signal = periodic_pelt(signal)
    normal = np.full((SIZE, SIZE, 3), [128, 128, 255], np.uint8)
    flow = np.full_like(normal, [128, 255, 0])
    albedo = np.full_like(normal, [145, 83, 46])
    elder = albedo.copy()
    orm = np.full_like(normal, [255, 220, 0])
    sss = np.zeros_like(normal)
    sss[:, :, 2] = 128

    def sample(x, y):
        return nd.map_coordinates(
            signal, [y * len(source), x * len(source)], order=1, mode="grid-wrap"
        )

    for key, (x, y, r, b) in CHART.items():
        Y, X = np.indices((b - y, r - x))
        u = ((X + 0.5) / (r - x) - PAD) / (1 - 2 * PAD)
        v = ((Y + 0.5) / (b - y) - PAD) / (1 - 2 * PAD)
        ang = (u - 0.5) * 2 * np.pi
        red = np.array([171.0, 88, 43])
        cream = np.array([239.0, 218, 182])
        dark = np.array([83.0, 53, 40])
        col = np.broadcast_to(red, (*u.shape, 3)).copy()
        frost = np.zeros_like(u)
        thickness = np.zeros_like(u)
        drift = np.zeros_like(u)
        tilt = np.zeros_like(u)
        coverage = np.ones_like(u)
        freq = (1.58, 1.22)
        gain = 0.88
        rough = 0.86
        length = np.full_like(u, 0.66)
        if key == "head":
            # Hair parts along the bridge of the nose and fans over both cheeks.
            side = np.sin(ang)
            drift = 0.16 * side * np.sin(np.pi * (v - 0.10)) + 0.038 * np.sin(
                ang * 2 + v * 4
            )
            tilt = 0.16 * side * np.pi * np.cos(np.pi * (v - 0.10)) + 0.152 * np.cos(
                ang * 2 + v * 4
            )
            # Cream cheek fans curve around a darker teardrop on each side
            # of the short muzzle. Fur-grain breaks the limits of each marking.
            phi = np.abs(ang)
            tuft = sample((u - drift) * 2.15 + 0.4, v * 1.80 + 0.23)
            stroke = 0.022 * np.tanh(4 * tuft)
            base = np.broadcast_to([169.0, 79.0, 46.0], (*u.shape, 3)).copy()
            base = mix(base, [142, 66, 44], smooth(1.03, 2.40, phi) * 0.60)
            cheek_r = ((phi - 1.24 - 0.40 * (v - 0.64)) / 0.36) ** 2 + (
                (v - 0.641 - 0.07 * (phi - 1.24)) / 0.183
            ) ** 2
            cheek = 1 - smooth(0.50, 1.32, cheek_r + 4.3 * stroke)
            muzzle_r = ((phi - 0.065) / 0.309) ** 2 + ((v - 0.696) / 0.122) ** 2
            muzzle = 1 - smooth(0.64, 1.26, muzzle_r + 2.6 * stroke)
            chin = np.exp(-((phi / 0.27) ** 4) - ((v - 0.821) / 0.075) ** 4)
            # Plum temples frame the clean ginger face; the cheek pigment sits
            # in separate soft islands around the compact muzzle.
            temple = smooth(0.73, 1.48, phi) * smooth(0.80, 0.38, v)
            col = mix(base, [118.0, 66.0, 87.0], temple * 0.83)
            spots = [
                (0.91, 0.437, 0.074, 0.030),
                (1.09, 0.408, 0.085, 0.034),
                (1.21, 0.451, 0.051, 0.020),
                (-0.94, 0.428, 0.085, 0.029),
                (-1.16, 0.415, 0.065, 0.027),
                (-1.29, 0.464, 0.042, 0.018),
            ]
            ink, gold = dapples(ang, v, spots, tuft)
            col = mix(mix(col, [124, 66, 54], 0.45 * ink), [231, 174, 96], 0.85 * gold)
            col = mix(col, [234.0, 219.0, 201.0], cheek)
            col = mix(col, [245.0, 233.0, 214.0], muzzle)
            col = mix(col, [223.0, 206.0, 184.0], chin * 0.95)
            ex = (phi - 0.48) / 0.235
            ey = (v - 0.53) / 0.097
            col = mix(
                col, [78.0, 38.0, 24.0], 0.63 * np.exp(-1.35 * (ex * ex + ey * ey))
            )
            bx = (phi - 0.44) / 0.173
            by = (v - 0.382 - 0.038 * bx**2 + 0.010 * bx) / (
                0.047 - 0.013 * np.tanh(bx)
            )
            brow = 1 - smooth(0.32, 1.30, bx * bx + by * by + 5.2 * stroke)
            col = mix(col, [246.0, 228.0, 204.0], brow)
            length += 0.32 * np.maximum(cheek, chin)
            orbital = np.exp(-0.68 * (ex * ex + ey * ey))
            length = length * (1 - np.maximum(muzzle, orbital)) + 0.15 * np.maximum(
                muzzle, orbital
            )
            frost = np.clip(
                0.65 * muzzle
                + 0.45 * cheek
                + 0.75 * brow
                + 0.10 * np.exp(-((ang / 0.55) ** 2) - ((v - 0.27) / 0.28) ** 2),
                0,
                1,
            )
        elif key == "body":
            length += 0.32 * (1 - smooth(0.85, 1.8, np.abs(ang)))
            bib = (1 - smooth(0.19, 0.72, np.abs(ang) / np.pi)) * smooth(1.02, 0.73, v)
            bib *= 1 - smooth(0.76, 1.06, v + 0.30 * np.abs(np.sin(ang)))
            col = mix(col, cream, bib)
            col = mix(
                col, [138, 69, 39], 0.46 * smooth(0.27, 0.85, np.abs(ang) / np.pi)
            )
            drift = 0.055 * np.sin(ang) * np.sin(v * 4)
            tilt = 0.22 * np.sin(ang) * np.cos(v * 4)
            frost = 0.16 * bib
            freq = (2.1, 1.6)
        elif key == "tail":
            length[:] = 0.99
            # One plume of velvet pigment. Isolated markings follow the side
            # of the tail; no circumference is painted as a closed band.
            edge = sample(u * 2.35, v * 2.10)
            lit_side = 0.5 + 0.5 * np.cos(ang - 0.55 - 1.72 * v)
            plum = smooth(
                0.07, 0.89, v + 0.24 * (1 - lit_side) + 0.032 * np.tanh(4 * edge)
            )
            col = mix([44.0, 87.0, 89.0], [111.0, 61.0, 95.0], plum)
            col = mix(
                col, [88.0, 131.0, 120.0], 0.49 * lit_side * (1 - smooth(0.12, 0.76, v))
            )
            tip = smooth(
                0.65, 0.98, v + 0.10 * np.cos(ang - 0.6) + 0.029 * np.tanh(4 * edge)
            )
            col = mix(col, [229.0, 159.0, 102.0], tip)
            spots = [
                (-2.7, 0.25, 0.17, 0.021),
                (-2.34, 0.39, 0.24, 0.032),
                (-2.7, 0.45, 0.11, 0.018),
                (-1.88, 0.47, 0.21, 0.032),
                (-1.56, 0.56, 0.12, 0.023),
                (-1.99, 0.59, 0.10, 0.018),
                (-0.70, 0.28, 0.15, 0.021),
                (-0.42, 0.37, 0.22, 0.038),
                (-0.62, 0.43, 0.12, 0.024),
                (0.08, 0.45, 0.19, 0.029),
                (0.43, 0.53, 0.14, 0.027),
                (0.19, 0.58, 0.10, 0.016),
                (1.54, 0.30, 0.18, 0.031),
                (1.88, 0.37, 0.23, 0.032),
                (1.67, 0.44, 0.13, 0.026),
                (2.16, 0.52, 0.18, 0.036),
                (2.43, 0.58, 0.11, 0.022),
            ]
            ink, gold = dapples(ang, v, spots, edge)
            col = mix(
                mix(col, [87.0, 57.0, 68.0], 0.66 * ink),
                [219.0, 165.0, 99.0],
                0.88 * gold,
            )
            frost = 0.22 * tip + 0.16 * gold
            drift = 0.058 * np.sin(ang + v * 6) + 0.027 * np.sin(2 * ang - v * 4)
            tilt = 0.35 * np.cos(ang + v * 6) - 0.108 * np.cos(2 * ang - v * 4)
            freq = (1.5, 1.9)
        elif key in ("ear", "earback"):
            rad = np.sqrt(((u - 0.5) * 2) ** 2 + ((v - 0.5) * 2) ** 2)
            top = smooth(0.43, 0.08, v) * smooth(0.17, 0.65, u)
            length = 0.61 + 0.38 * smooth(0.30, 0.57, rad)
            if key == "ear":
                col = mix([53, 40, 37], [87, 62, 48], smooth(0.12, 0.64, rad))
                col = mix(col, [249, 230, 198], smooth(0.59, 0.78, rad))
                base = smooth(0.70, 0.15, u) * smooth(0.43, 0.87, v)
                col = mix(col, cream, base * 0.94)
                thickness = (1 - smooth(0.35, 0.95, rad)) * 0.45 + 0.08 * (
                    1 - smooth(0.84, 1, rad)
                )
                # Independent of lighting: the recessed bowl, rolled rim and
                # silhouette strands are geometry; this is their diffuse pelt.
                col = mix(
                    col,
                    ear_furnishing(ear_study, u, v),
                    0.93 * (1 - smooth(0.89, 1.00, rad)),
                )
                gain = 0.40
                coverage = 0.64 + 0.36 * smooth(0.40, 0.87, rad)
                rough = 0.78
            if key == "earback":
                col = mix(col, [119, 63, 41], 0.42 * top)
                col = mix(col, [239, 215, 183], smooth(0.73, 0.96, rad))
            frost = 0.9 * top + 0.12 * smooth(0.4, 0.85, rad)
            drift = 0.32 * (1 - v) ** 2
            tilt = -0.64 * (1 - v)
            freq = (1, 1.16)
        elif key in ("arm", "leg"):
            length = 0.67 - 0.52 * smooth(0.53, 0.84, v)
            foot = smooth(0.50, 0.86, v)
            col = mix(col, dark if key == "arm" else cream, foot)
            drift = 0.05 * np.sin(ang + v * 3)
            tilt = 0.15 * np.cos(ang + v * 3)
            freq = (1.3, 1.45)
        elif key == "brow":
            col[:] = [46, 26, 23]
            freq = (1.1, 0.6)
        elif key == "lid":
            col[:] = [77, 42, 26]
            length[:] = 0.15
            freq = (1.2, 0.65)
        elif key == "pad":
            col[:] = [59, 43, 48]
            rough, gain = 0.68, 0.16
            length *= 0
            coverage *= 0
        elif key == "claw":
            col = mix([95.0, 77.0, 62.0], [207.0, 183.0, 151.0], smooth(0, 0.90, v))
            rough, gain = 0.49, 0.18
            length *= 0
            coverage *= 0
        elif key == "nose":
            col[:] = [39, 33, 34]
            length[:] = 0.15
            rough = 0.30
            gain = 0.12
            coverage *= 0
        elif key == "eye":
            length[:] = 0
            xx = (u - 0.5) * 2
            yy = (v - 0.5) * 2
            radius = np.hypot(xx, yy)
            iris = np.asarray(
                Image.open(GROOM / "iris-study.jpg").convert("RGB"), float
            )
            warp = np.interp(
                radius, [0, 0.39, 0.69, 2], [0, 0.280, 0.69, 2]
            ) / np.maximum(0.0001, radius)
            xx = (u - 0.5) * warp / 0.72 + 0.5
            yy = (v - 0.5) * warp / 0.72 + 0.5
            col = np.stack(
                [
                    nd.map_coordinates(
                        iris[:, :, k],
                        [yy * (len(iris) - 1), xx * (len(iris) - 1)],
                        order=1,
                        mode="nearest",
                    )
                    for k in range(3)
                ],
                -1,
            )
            fibers = col @ [0.27, 0.58, 0.15]
            amber = np.stack(
                (13 + 1.52 * fibers, 8 + 0.91 * fibers, 4 + 0.43 * fibers), -1
            )
            amber *= (0.76 + 0.24 * smooth(0.18, 0.78, v))[..., None]
            amber = mix(
                amber * [0.78, 0.72, 0.69], [32, 19, 14], smooth(0.505, 0.60, radius)
            )
            col = mix([2.0, 2.0, 2.0], amber, smooth(0.337, 0.375, radius))
            col = mix(col, [225, 206, 174], smooth(0.635, 0.735, radius))
            rough = 0.24
            gain = 0
            coverage *= 0
        if key in ("body", "arm", "leg"):
            col[:] = [244.0, 239.0, 229.0]
        grain = sample((u - drift) * freq[0] + 0.23, v * freq[1] + 0.17)
        guard = sample(
            (u - drift * 0.83) * freq[0] * 1.81 + 0.7, v * freq[1] * 1.65 + 0.41
        )
        hair = 0.72 * grain + 0.28 * guard
        if key == "arm":
            # Individual lighter arm hairs carry into the darker paw along
            # the length of the hair rather than tracing a transverse cuff.
            transition = np.exp(-(((v - 0.57) / 0.24) ** 2))
            flecks = np.tanh(4.2 * grain)
            col *= (1 - 0.11 * transition * (1 - flecks))[..., None]
        if key in ("head", "body", "tail", "arm", "leg", "ear", "earback"):
            pattern = lock_sample(
                locks_src, 0, 0.56 + ang * 0.92 + 0.12 * np.sin(7 * v + ang), v * 2.16
            )
            if key == "head":
                cheeks = smooth(0.52, 1.00, np.abs(ang)) * smooth(0.38, 0.59, v)
                cheek_lock = lock_sample(
                    locks_src, 1, np.abs(ang) * 1.12 + 0.18 * np.sin(4 * v), v * 2.56
                )
                pattern += (cheek_lock - pattern) * cheeks
            elif key == "body":
                pattern = lock_sample(
                    locks_src,
                    2,
                    0.5 + ang * 0.77 + 0.092 * np.sin(9 * v),
                    1.45 * v + 0.05,
                )
            elif key == "tail":
                pattern = lock_sample(
                    locks_src, 4, 2.4 * u + 0.16 * np.sin(v * 8), 2.1 * v
                )
            elif key.startswith("ear"):
                pattern = lock_sample(locks_src, 3, 2 * u + 0.32 * v, 1.8 * v)
            fine = lock_sample(locks_src, 0, (u - drift) * 6.84, 3.75 * v + 0.23 * u)
            hair = 0.48 * hair + 0.70 * pattern + 0.43 * fine
        relief = hair * coverage
        if key == "nose":
            rand = np.random.default_rng(724)
            hits = rand.uniform(size=u.shape) > 0.967
            dist = nd.distance_transform_edt(~hits)
            relief = np.sin(np.minimum(dist / 4.8, 1) * np.pi / 2) * 0.28
            hair = relief - 0.18
        # Direction measured in normalized atlas texture space, +V is glTF down.
        vx = tilt * (r - x) / (b - y)
        vy = np.ones_like(vx)
        if key == "head":
            crown_flow = (1 - smooth(0.10, 0.35, v)) * (
                1 - smooth(0.7, 1.0, np.abs(ang) / np.pi)
            )
            vx = vx * (1 - crown_flow) + np.sin(ang + 0.24) * crown_flow
            vy = vy * (1 - crown_flow) - np.cos(ang + 0.24) * crown_flow
        l = np.maximum(1e-8, np.sqrt(vx * vx + vy * vy))
        region = np.s_[y:b, x:r]
        flow[region] = np.uint8(
            np.clip(
                np.stack((0.5 + 0.5 * vx / l, 0.5 + 0.5 * vy / l, coverage), -1) * 255
                + 0.5,
                0,
                255,
            )
        )
        if key == "arm":
            # Small broken amber freckles in the blue-green portion of each forearm.
            ink, gold = dapples(
                ang,
                v,
                [
                    (-1.6, 0.53, 0.24, 0.032),
                    (-1.13, 0.58, 0.30, 0.045),
                    (-1.42, 0.63, 0.13, 0.023),
                    (1.53, 0.528, 0.19, 0.032),
                    (1.11, 0.56, 0.28, 0.037),
                    (1.35, 0.62, 0.13, 0.020),
                ],
                grain,
            )
            col = mix(col, [254.0, 213.0, 143.0], gold * 0.96)
        col *= np.exp(gain * hair[..., None])
        col = np.clip(col, 0, 255)
        frosting = np.clip(frost * (0.55 + 0.45 * smooth(-0.14, 0.25, guard)), 0, 0.94)
        silver = np.array([226, 222, 209]) * np.exp(0.40 * hair[..., None])
        albedo[region] = col.astype("u1")
        elder[region] = np.clip(mix(col, silver, frosting), 0, 255).astype("u1")
        dy, dx = np.gradient(nd.gaussian_filter(relief, 0.62))
        n = np.stack((-dx * 1.45, dy * 1.45, np.ones_like(u)), -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        normal[region] = np.rint((n + 1) * 127.5).astype("u1")
        occlusion = np.clip(0.96 + 0.19 * relief - 0.12 * thickness, 0.73, 1)
        orm[region] = np.uint8(
            np.clip(
                np.stack((occlusion, rough + 0.09 * relief, 0 * u), -1) * 255, 0, 255
            )
        )
        clumps = 0.73 + 0.23 * np.tanh(3.1 * grain)
        sss[region] = np.rint(
            np.clip(np.stack((thickness, length, clumps), -1), 0, 1) * 255
        ).astype("u1")
    for name, im in (
        ("albedo", albedo),
        ("elder-albedo", elder),
        ("fur-normal", normal),
        ("roughness-ao", orm),
        ("fur-flow", flow),
        ("ear-sss", sss),
    ):
        join_coat_chart(im, name)
        Image.fromarray(im).save(GROOM / (name + ".png"))
    locks()


def join_coat_chart(atlas, name):
    """Use one continuous longitude/height chart through the sculpted throat."""
    yy, xx = np.indices((1504, 1024))
    u = ((xx + 0.5) / 1024 - PAD) / (1 - 2 * PAD)
    height = 2.01 - 1.67 * ((yy + 0.5) / 1504 - PAD) / (1 - 2 * PAD)
    layers = []
    for key, v in (("head", (2.01 - height) / 0.76), ("body", (1.37 - height) / 1.02)):
        x, y, r, b = CHART[key]
        local = atlas[y:b, x:r]
        cols = np.clip((u * (1 - 2 * PAD) + PAD) * (r - x) - 0.5, 0, r - x - 1)
        rows = np.clip((v * (1 - 2 * PAD) + PAD) * (b - y) - 0.5, 0, b - y - 1)
        channels = local[:, :, None] if local.ndim == 2 else local
        layers.append(
            np.stack(
                [
                    nd.map_coordinates(
                        channels[:, :, i].astype("f"), [rows, cols], order=1
                    )
                    for i in range(channels.shape[2])
                ],
                -1,
            )
        )
    blend = smooth(1.17, 1.39, height)[..., None]
    if name in ("albedo", "elder-albedo"):
        # Bake the breast marking once across the continuous chart. Baking
        # pigment and then blending vertex colors again would bleach the nape.
        angle = (u - 0.5) * 2 * np.pi
        rx = np.interp(
            height,
            [0.38, 0.57, 0.76, 0.94, 1.22, 1.38],
            [0.23, 0.34, 0.34, 0.32, 0.25, 0.35],
        )
        rz = np.interp(
            height,
            [0.38, 0.57, 0.76, 0.94, 1.22, 1.38],
            [0.18, 0.26, 0.26, 0.23, 0.18, 0.25],
        )
        z = 0.012 + rz * np.cos(angle)
        pigment = body_pigment(rx * np.sin(angle), height, z)
        # Bake all front pigment into the torso chart. This preserves strands
        # smaller than triangles, even on the distance meshes.
        ink, gold = dapples(
            angle,
            height,
            [
                (1.42, 0.91, 0.16, 0.028),
                (1.77, 0.85, 0.205, 0.039),
                (1.64, 0.77, 0.12, 0.023),
                (2.05, 0.72, 0.15, 0.026),
                (-1.48, 0.90, 0.17, 0.028),
                (-1.79, 0.81, 0.22, 0.038),
                (-1.57, 0.75, 0.10, 0.022),
                (-2.05, 0.69, 0.14, 0.028),
            ],
            np.sin(31 * angle + 99 * height) * 0.26,
        )
        pigment = mix(
            mix(pigment, [76.0, 49.0, 66.0], ink * 0.43),
            [219.0, 161.0, 91.0],
            gold * 0.90,
        )
        pigment_weight = torso_atlas_weight(rx * np.sin(angle), height, z)
        natural = body_pigment(rx * np.sin(angle), height, z)
        layers[1] *= (natural / [244.0, 239.0, 229.0]) ** pigment_weight[..., None] * (
            pigment / natural
        )
        # Compensate for the vertex-color stage when painting silver tips.
        vertex = (pigment / [244.0, 239.0, 229.0]) ** (1 - pigment_weight[..., None])
        v = (1.37 - height) / 1.02
        central = (
            np.exp(-((angle / (0.55 + 0.12 * np.cos(5 * v))) ** 2))
            * smooth(0.41, 0.68, height)
            * (1 - smooth(1.19, 1.35, height))
        )
        wave = angle * 15 + 6 * np.abs(v - 0.38) + 2.2 * np.sin(angle * 6 + v * 9)
        grain = layers[1].mean(2) / np.maximum(
            1,
            (
                pigment ** pigment_weight[..., None]
                * np.array([244, 239, 229]) ** (1 - pigment_weight[..., None])
            ).mean(2),
        )
        streak = (
            central
            * (0.40 + 0.60 * (0.5 + 0.5 * np.sin(wave)) ** 1.8)
            * smooth(0.87, 1.11, grain)
        )
        # Apply vertex color once in the shader. Concentrated chest frosting
        # lives on the torso atlas rather than spreading onto the forelimbs.
        silver = [202, 192, 176] if name == "elder-albedo" else [168, 151, 129]
        layers[1] = mix(
            layers[1], np.asarray(silver) / np.maximum(0.10, vertex), streak * 0.84
        )
    pixels = layers[0] * blend + layers[1] * (1 - blend)
    if name == "fur-normal":
        n = pixels / 127.5 - 1
        pixels = (
            n / np.maximum(1.0e-6, np.linalg.norm(n, axis=2, keepdims=True)) + 1
        ) * 127.5
    if name == "fur-flow":
        rg = pixels[:, :, :2] / 127.5 - 1
        pixels[:, :, :2] = (
            rg / np.maximum(1.0e-6, np.linalg.norm(rg, axis=2, keepdims=True)) + 1
        ) * 127.5
    atlas[:1504, :1024] = (
        np.rint(pixels if atlas.ndim == 3 else pixels[:, :, 0])
        .clip(0, 255)
        .astype("u1")
    )


def locks():
    # Each tile contains an actual tapered fan of individual, slightly parted
    # hairs. The alpha mip chain can resolve a whole lock or its outer strands.
    rng = np.random.default_rng(224)
    n = 512
    s = 3
    rgba = Image.new("RGBA", (n * s, n * s), (240, 232, 215, 0))
    draw = ImageDraw.Draw(rgba)
    for i in range(4):
        origin = np.array([i % 2, i // 2]) * 256
        for _ in range(73):
            root = rng.normal(0, 0.185)
            tip = root * 0.74 + rng.normal(0, 0.085)
            length = np.clip(
                rng.normal(0.69 + 0.18 * (1 - abs(root) * 2), 0.12), 0.33, 0.96
            )
            emergence = rng.uniform(0.025, 0.20)
            phase = rng.normal(0, 0.045)
            t = np.linspace(0, 1, 15)
            u = (
                0.49
                + root * (1 - t)
                + tip * t
                + phase * np.sin(t * np.pi)
                + 0.024 * np.sin(4 * t + i)
            )
            v = 0.971 - length * t
            line = (np.stack((u.clip(0.025, 0.975), v), -1) * 255 + origin) * s
            for j in range(len(t) - 1):
                root_color = [
                    [250, 235, 218],
                    [255, 251, 241],
                    [203, 191, 179],
                    [246, 239, 228],
                ][i]
                dye = tuple(round(c + (255 - c) * t[j]) for c in root_color)
                draw.line(
                    [tuple(line[j]), tuple(line[j + 1])],
                    fill=(
                        *dye,
                        int(250 * smooth(0, emergence, t[j]) * (1 - 0.36 * t[j] ** 2)),
                    ),
                    width=max(1, round((1.04 - 0.79 * t[j]) * s)),
                )
    rgba.resize((n, n), Image.Resampling.LANCZOS).save(GROOM / "guard-hairs.png")


if __name__ == "__main__":
    paint()

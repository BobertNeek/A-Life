"""Sculpt the 900 m island from coastal, drainage, bench and trail control curves.

Run with system Python (NumPy, SciPy, Pillow). Z increases southward.
"""

import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline, PchipInterpolator, RBFInterpolator
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates/alife_game_app/assets/landscape/island-v2"
FIELD = ROOT / "crates/alife_world/assets/island-v2.bin"
N = 321
STEP = 900 / (N - 1)

# Traverse clockwise from the north cliff. The eastern barrier spit doubles
# back around the lagoon. Two unequal headlands enclose the crescent beach.
COAST = [
    (0, -384),
    (45, -379),
    (72, -395),
    (100, -378),
    (134, -382),
    (157, -350),
    (223, -330),
    (241, -296),
    (284, -291),
    (279, -256),
    (326, -230),
    (315, -193),
    (377, -136),
    (354, -106),
    (367, -77),
    (345, -45),
    (363, -22),
    (335, 17),
    (355, 63),
    (342, 111),
    (319, 136),
    (328, 101),
    (318, 58),
    (297, 46),
    (282, 62),
    (278, 99),
    (294, 127),
    (288, 164),
    (263, 199),
    (274, 230),
    (245, 267),
    (243, 300),
    (224, 342),
    (208, 356),
    (180, 342),
    (148, 328),
    (108, 321),
    (70, 326),
    (43, 323),
    (6, 339),
    (-28, 360),
    (-62, 356),
    (-72, 331),
    (-116, 327),
    (-145, 299),
    (-164, 289),
    (-188, 288),
    (-209, 303),
    (-239, 292),
    (-236, 257),
    (-274, 244),
    (-284, 206),
    (-326, 186),
    (-314, 149),
    (-350, 126),
    (-334, 76),
    (-378, 34),
    (-358, 0),
    (-371, -36),
    (-344, -73),
    (-365, -119),
    (-340, -137),
    (-349, -193),
    (-305, -214),
    (-311, -247),
    (-274, -259),
    (-259, -302),
    (-217, -315),
    (-204, -346),
    (-158, -344),
    (-133, -366),
    (-92, -358),
    (-71, -381),
    (-42, -371),
]
RIVER = [
    (4, -29),
    (16, -3),
    (10, 12),
    (-18, 29),
    (-37, 44),
    (-36, 57),
    (-10, 67),
    (23, 72),
    (36, 83),
    (36, 98),
    (15, 130),
    (-2, 148),
    (-3, 158),
    (10, 170),
    (38, 181),
    (47, 198),
    (25, 220),
    (14, 237),
    (15, 248),
    (7, 264),
    (9, 278),
    (33, 288),
    (49, 302),
    (45, 320),
    (47, 337),
]
GORGE = [
    (8, -222),
    (4, -204),
    (-11, -182),
    (-8, -166),
    (3, -151),
    (0, -135),
    (-15, -118),
    (-19, -103),
    (-11, -84),
    (0, -67),
]
SWITCH = [
    (46, -76, 22),
    (55, -94, 27),
    (49, -108, 31),
    (25, -118, 35),
    (20, -127, 39),
    (39, -139, 44),
    (59, -151, 50),
    (57, -162, 54),
    (31, -169, 59),
    (27, -181, 63),
    (55, -190, 68),
    (81, -202, 73),
    (110, -200, 75),
]
ASCENT = [
    (110, -200, 75),
    (137, -217, 80),
    (151, -241, 86),
    (128, -260, 94),
    (95, -256, 103),
    (70, -264, 112),
    (81, -280, 119),
    (72, -302, 127),
    (51, -316, 134),
    (31, -308, 140),
    (20, -290, 145),
]
PINE_PASS = [
    (-240, -10, 32),
    (-251, -29, 36),
    (-239, -48, 41),
    (-211, -62, 48),
    (-197, -81, 54),
    (-209, -101, 61),
    (-234, -116, 67),
    (-241, -136, 72),
    (-226, -151, 78),
    (-210, -170, 85),
]
NORTH_RIM = [
    (-210, -170, 85),
    (-230, -192, 81),
    (-229, -225, 76),
    (-215, -249, 72),
    (-197, -274, 66),
    (-175, -291, 61),
    (-160, -318, 53),
    (-132, -332, 48),
    (-105, -337, 45),
    (-81, -350, 43),
    (-62, -356, 44),
    (-39, -355, 46),
    (-20, -362, 44),
    (0, -370, 40),
]
COVE_PATH = [
    (-210, 180, 22),
    (-204, 202, 19),
    (-212, 224, 16),
    (-203, 245, 12),
    (-188, 254, 9),
    (-176, 264, 7),
    (-180, 275, 5.5),
]
ZONES = {
    "nursery": (95, 185),
    "orchard": (110, 80),
    "beach": (90, 310),
    "lake shore": (46, -76),
    "bridge bank": (29, 130),
    "ford": (25, 220),
    "tidepool cove": (-180, 275),
    "woods": (-210, 180),
    "ravine": (-140, 90),
    "meadow": (-240, -10),
    "marsh": (260, 75),
    "gorge trail": (20, -127),
    "terraces": (230, -60),
    "highlands": (-210, -170),
    "springs": (110, -200),
    "summit": (20, -290),
    "north cliffs": (0, -370),
}


def smooth(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def mix(a, b, w):
    return a + (b - a) * w


def curve(points, closed=False):
    p = np.array(points + ([points[0]] if closed else []), dtype=float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    s = np.linspace(0, t[-1], int(t[-1] * 2) + 1)
    xy = CubicSpline(t, p[:, :2], bc_type="periodic" if closed else "natural")(s)
    return xy, PchipInterpolator(t, p[:, 2])(s) if p.shape[1] == 3 else None


def noise(x, z, length, seed):
    # A fixed world-space lattice shared by mesh and texture resolutions.
    rng = np.random.default_rng(seed)
    lattice = rng.uniform(-1, 1, (int(1400 / length) + 8,) * 2)
    return nd.map_coordinates(
        lattice, [(z + 650) / length, (x + 650) / length], order=3, mode="reflect"
    )


def distance_line(x, z, controls):
    xy, heights = curve(controls)
    d, idx = cKDTree(xy).query(np.column_stack((x.ravel(), z.ravel())))
    return d.reshape(x.shape), heights[idx].reshape(
        x.shape
    ) if heights is not None else None


def footprint(x, z, cx, cz, rx, rz):
    return np.hypot((x - cx) / rx, (z - cz) / rz)


def sculpt():
    axis = np.linspace(-450, 450, N)
    x, z = np.meshgrid(axis, axis)
    broad = noise(x, z, 48, 105)
    folds = noise(x, z, 21, 71)
    grit = noise(x, z, 8, 35)
    shore, _ = curve(COAST, True)
    stamp = Image.new("L", (N, N))
    ImageDraw.Draw(stamp).polygon([tuple(p) for p in (shore + 450) / STEP], fill=1)
    distance = (
        cKDTree(shore)
        .query(np.column_stack((x.ravel(), z.ravel())))[0]
        .reshape(x.shape)
    )
    inland = (
        distance * (2 * np.asarray(stamp, dtype=float) - 1) + 1.8 * folds + 0.8 * grit
    )

    # Interpolated regional divides. Extra saddles keep the mountain mass
    # asymmetric and give the two flanks distinct watersheds.
    pins = [
        (95, 185, 10),
        (110, 80, 16),
        (90, 310, 4),
        (-180, 275, 7),
        (-210, 180, 22),
        (-140, 90, 22),
        (-240, -10, 32),
        (260, 75, 4),
        (0, -40, 25),
        (0, -135, 51),
        (230, -60, 48),
        (-210, -170, 85),
        (110, -200, 75),
        (20, -290, 144),
        (0, -370, 43),
        (-95, -272, 92),
        (-138, -310, 58),
        (-235, -245, 67),
        (-54, -203, 91),
        (59, -225, 81),
        (171, -260, 68),
        (84, -328, 78),
        (22, -336, 85),
        (-53, -324, 71),
        (26, -267, 126),
        (60, -285, 117),
        (-47, -262, 105),
        (166, -112, 53),
        (-102, -87, 44),
        (-215, 92, 35),
        (-69, 161, 19),
        (182, 168, 18),
        (-65, 292, 12),
        (199, 286, 16),
        (-300, -30, 40),
        (-299, -170, 59),
        (290, -145, 40),
    ]
    # Establish the elevation of the whole mountainside around each pass
    # first. A narrow trail cut into an unrelated mountain produces a berm.
    guides = {(cx, cz): level for cx, cz, level in pins}
    for cx, cz, level in SWITCH + ASCENT + PINE_PASS + NORTH_RIM:
        guides[cx, cz] = level
    p = np.array([(cx, cz, level) for (cx, cz), level in guides.items()])
    h = RBFInterpolator(p[:, :2] / 100, p[:, 2], smoothing=0.012)(
        np.column_stack((x.ravel(), z.ravel())) / 100
    ).reshape(x.shape)
    alpine = smooth(33, 105, h)
    h += (
        (2.2 + 8 * alpine) * broad
        + (1 + 5 * alpine) * folds
        + (0.22 + 2.3 * alpine) * grit
    )
    # Dipping strata and narrow clefts crossing the northern massif. The
    # outcrop bands terminate as the dip changes between the two shoulders.
    dip = noise(x + 0.31 * z, z * 0.38, 18, 92) + 0.27 * folds
    h += alpine * (
        4.8 * np.tanh(3.8 * dip) - 3.3 * np.exp(-(((dip + 0.28) / 0.12) ** 2))
    )
    # Hand-cut branching glacial gullies; wide at their mouths, narrow at the crest.
    for line in [
        [(8, -284), (-17, -268), (-28, -242), (-62, -213), (-90, -193)],
        [(13, -283), (9, -262), (18, -246), (6, -215)],
        [(29, -286), (50, -270), (53, -248), (81, -219)],
        [(19, -300), (-1, -316), (-17, -343), (-31, -355)],
        [(38, -296), (63, -311), (88, -318), (113, -342)],
        [(-191, -191), (-170, -167), (-132, -147), (-118, -111)],
    ]:
        d, _ = distance_line(x, z, line)
        h -= (
            (5 + 6 * alpine)
            * np.exp(-((d / (7 + 4 * broad)) ** 2))
            * smooth(5, 28, np.hypot(x - 20, z + 290))
        )
    # Coastal platform tapers over a long sandy beach but breaks sharply at the north cliffs.
    cliff = smooth(100, 295, -z)
    shelf = np.clip(inland, -110, 75) * mix(0.135, 0.31, cliff)
    h = mix(shelf, h, smooth(mix(3, 0, cliff), mix(75, 29 + 10 * broad, cliff), inland))
    h = np.maximum(h, -19 + 1.5 * broad)
    for cx, cz, rx, rz, top in [
        (-60, -402, 9, 16, 23),
        (-34, -396, 6, 8, 12),
        (65, -413, 12, 8, 17),
        (-218, 325, 10, 7, 10),
        (-244, 315, 7, 9, 8),
    ]:
        r = footprint(x + 1.7 * grit, z + 2 * folds, cx, cz, rx, rz)
        h = np.maximum(
            h,
            top * (1 - smooth(0.4, 1.45, r))
            - 9 * smooth(0.8, 1.5, r)
            - 12 * smooth(1.4, 2, r),
        )
    # Plucked bedrock toes run out under the water at the cove, the two
    # headlands and the cliffs. Broad, broken slabs share the collision field.
    rng = np.random.default_rng(612)
    for cx, cz, sx, sz, count in [
        (-204, 286, 37, 23, 28),
        (-57, 344, 28, 21, 22),
        (218, 331, 24, 24, 18),
        (8, -381, 83, 21, 36),
        (-320, -118, 26, 88, 24),
    ]:
        for _ in range(count):
            px, pz = rng.normal((cx, cz), (sx, sz))
            length, width = rng.uniform(6, 17), rng.uniform(2.5, 7)
            angle = rng.uniform(-0.5, 0.5) + 0.68
            along = (x - px) * np.cos(angle) + (z - pz) * np.sin(angle)
            across = -(x - px) * np.sin(angle) + (z - pz) * np.cos(angle)
            radius = np.hypot(along / length, (across + grit) / width)
            slab = (
                rng.uniform(1.6, 5)
                * (1 - smooth(0.23, 1.2, radius))
                * (1 + 0.28 * np.tanh(along / 6))
            )
            h += slab * smooth(-7, -1, h) * (1 - smooth(25, 46, h))

    def bench(cx, cz, rx, rz, level):
        nonlocal h
        r = footprint(x + 2 * folds, z + 2 * broad, cx, cz, rx, rz)
        h = mix(h, level, 1 - smooth(0.60, 1.38, r))
        return r

    bench(95, 185, 52, 47, 10 - 0.031 * (z - 185) + 0.30 * folds)
    h += (
        3.7
        * np.exp(-(((footprint(x, z, 95, 185, 54, 46) - 1.03) / 0.24) ** 2))
        * smooth(212, 168, z)
    )
    bench(110, 80, 56, 34, 16 - 0.022 * (z - 80) + 0.28 * folds)
    bench(-240, -10, 65, 49, 32 - 0.04 * (z + 10) + 2 * broad + 0.7 * folds)
    bench(-210, 180, 48, 38, 22 + 1.8 * broad + 0.7 * folds)
    bench(-140, 90, 38, 27, 21 + 0.04 * (x + 140) + folds)
    bench(-210, -170, 34, 22, 85 + 1.7 * folds)
    bench(0, -370, 19, 14, 40 + 0.13 * x + 0.6 * folds)
    bench(
        20, -290, 11, 10, 145 - 0.022 * ((x - 20) ** 2 + (z + 290) ** 2) + 0.25 * grit
    )
    for cx, cz, rx, rz, level in [
        (235, -100, 62, 28, 58),
        (230, -60, 69, 26, 48),
        (215, -32, 64, 22, 36),
        (207, -5, 45, 20, 24),
    ]:
        bench(cx, cz, rx, rz, level + 0.05 * (x - cx) - 0.045 * (z - cz) + 0.8 * folds)
    bench(260, 75, 38, 37, 4 + 0.04 * (260 - x) + 0.55 * folds)
    bench(110, -200, 44, 36, 75 + 0.065 * (x - 110) - 0.11 * (z + 200) + 0.7 * folds)
    # Water level is a surface only inside these basin masks, never a global
    # 18 m plane. The deep channel narrows onto a submerged gravel bar at the ford.
    water = np.zeros_like(h)

    def pool(cx, cz, rx, rz, level, depth, rim):
        nonlocal h, water
        r = footprint(x + 1.6 * folds, z + 1.5 * broad, cx, cz, rx, rz)
        bowl = level - depth + (depth + rim) * smooth(0.15, 1.03, r)
        h = mix(h, bowl, 1 - smooth(0.95, 1.45, r))
        water = np.where(r < 1.09, level, water)

    for px, pz, rx, rz, level in [
        (128, -213, 13, 8, 77),
        (115, -193, 12, 7, 74),
        (95, -183, 10, 6, 72),
    ]:
        pool(px, pz, rx, rz, level, 1.25, 0.85)
    for px, pz, rx, rz in [(-191, 280, 8, 5), (-202, 275, 7, 4), (-174, 284, 6, 4)]:
        pool(px, pz, rx, rz, 0.8, 1.2, 1)
    pool(270, 92, 15, 21, 2.1, 1.4, 0.8)
    # The lake has two lobes, little gravel points and a rocky outer rim.
    lake = np.minimum(
        footprint(x + 10 * folds + 0.40 * (z + 44), z + 6 * broad, -7, -44, 56, 39),
        footprint(x + 5 * folds, z, 15, -21, 30, 32),
    )
    h = mix(
        h,
        11.8 + 9.3 * smooth(0.13, 1.08, lake) + 0.4 * folds,
        1 - smooth(0.98, 1.43, lake),
    )
    water = np.where(lake < 1.15, 18, water)

    def channel(line, stage, width, depth, banks, levee=False):
        nonlocal h, water
        d, _ = distance_line(x, z, line)
        r = d / width
        bed = stage - depth + (depth + banks) * smooth(0.2, 1.45, r)
        valley = mix(bed, h, smooth(0.95, 2.6, r))
        h = np.minimum(h, valley)
        # Give incised bends a real enclosing bank where the surrounding
        # floodplain is locally below the river stage.
        if levee:
            lip = (
                smooth(0.75, 1.37, r)
                * (1 - smooth(1.45, 2.5, r))
                * smooth(8, 23, z)
                * smooth(1, 5, stage)
            )
            h = mix(h, np.maximum(h, bed), lip)
        water = np.where(r < 1.35, np.maximum(water, stage), water)
        return d

    stage = np.interp(
        z,
        [-20, 0, 70, 130, 185, 220, 277, 317, 345],
        [18, 18, 14.1, 10.7, 7.5, 5.1, 2.3, 0, 0],
    )
    ford = np.exp(-(((z - 220) / 9) ** 2))
    width = 8.8 + 2 * folds + 2 * broad + 3 * ford + 3 * np.exp(-(((z - 74) / 16) ** 2))
    river = channel(RIVER, stage, width, 2.1 - 1.88 * ford, 2.4, levee=True)
    brook = [(36, 181), (49, 178), (57, 185), (56, 197), (47, 201)]
    channel(brook, stage, 3.1, 0.42, 0.8)
    fall_stage = (
        18
        + 2 * smooth(88, 106, -z)
        + 8 * smooth(113, 120, -z)
        + 5 * smooth(127, 141, -z)
    )
    fall_stage += (
        12 * smooth(151, 158, -z)
        + 6 * smooth(167, 180, -z)
        + 15 * smooth(184, 192, -z)
        + 10 * smooth(202, 219, -z)
    )
    gorge, _ = distance_line(x, z, GORGE)
    flank = gorge * (0.17 + 0.06 * folds) + 0.013 * gorge**2
    # Widen the incised valley into its old glacial bowl at the lake.
    apron = 1 - smooth(29, 61, gorge)
    h = mix(
        h,
        np.minimum(h, fall_stage + flank),
        apron * smooth(-76, -96, z) * smooth(-233, -217, z),
    )
    gorge = channel(GORGE, fall_stage, 7.2 + 1.3 * folds, 1.25, 3.5)
    # Gate the upstream stage against bed elevations at the springhead.
    water = np.where((z < -221) & (gorge < 11), 0, water)
    trail = np.full_like(h, 1e4)
    for points in (COVE_PATH, PINE_PASS, NORTH_RIM, SWITCH, ASCENT):
        d, grade = distance_line(x, z, points)
        shoulder = np.clip(9 + 1.35 * abs(h - grade), 12, 34)
        h = mix(h, grade + 0.09 * grit, 1 - smooth(3.8, shoulder, d))
        trail = np.minimum(trail, d)
    return (
        x,
        z,
        h,
        water,
        {
            "inland": inland,
            "lake": lake,
            "river": river,
            "gorge": gorge,
            "trail": trail,
        },
    )


if __name__ == "__main__":
    from build_island_v2_cover import cover
    from build_island_v2_material import paint
    from build_island_v2_mesh import export, register, verify

    OUT.mkdir(parents=True, exist_ok=True)
    x, z, h, water, masks = sculpt()
    h = h.astype("<f4")
    FIELD.write_bytes(
        struct.pack("<8sIIfffI", b"HLAND001", N, N, -450, -450, STEP, 0) + h.tobytes()
    )
    pigment = paint(x, z, h, water, masks)
    export(x, z, h, water, pigment, masks)
    print("Near groundcover triangles", cover(h, water, masks), flush=True)
    verify(water)
    register()

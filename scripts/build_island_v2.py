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
    (0, -386),
    (57, -378),
    (97, -389),
    (148, -338),
    (190, -322),
    (233, -327),
    (242, -299),
    (228, -264),
    (251, -224),
    (315, -189),
    (329, -155),
    (306, -116),
    (299, -95),
    (310, -68),
    (351, -50),
    (385, -20),
    (405, 21),
    (423, 49),
    (416, 64),
    (380, 63),
    (362, 81),
    (354, 124),
    (332, 147),
    (321, 135),
    (331, 99),
    (327, 70),
    (309, 55),
    (292, 64),
    (280, 96),
    (289, 130),
    (299, 161),
    (264, 182),
    (231, 193),
    (216, 219),
    (213, 255),
    (230, 309),
    (236, 356),
    (216, 393),
    (188, 411),
    (178, 402),
    (184, 369),
    (170, 344),
    (139, 325),
    (93, 317),
    (54, 312),
    (15, 318),
    (-23, 342),
    (-44, 378),
    (-48, 400),
    (-63, 405),
    (-89, 375),
    (-112, 332),
    (-133, 313),
    (-153, 291),
    (-177, 279),
    (-204, 282),
    (-225, 303),
    (-250, 322),
    (-281, 316),
    (-291, 290),
    (-274, 272),
    (-242, 247),
    (-244, 218),
    (-276, 186),
    (-293, 149),
    (-287, 112),
    (-304, 85),
    (-348, 64),
    (-394, 58),
    (-427, 30),
    (-435, 8),
    (-416, -2),
    (-393, -7),
    (-381, -28),
    (-348, -37),
    (-290, -44),
    (-265, -63),
    (-274, -96),
    (-303, -137),
    (-337, -171),
    (-331, -205),
    (-297, -232),
    (-283, -269),
    (-249, -294),
    (-198, -296),
    (-166, -325),
    (-148, -351),
    (-105, -346),
    (-66, -365),
    (-45, -388),
]
# One long diagonal reach below a confined upper pool. The low river cuts
# along the west side of the clearing, swings over the ford and divides at sea.
RIVER = [
    (5, -28),
    (26, -4),
    (39, 14),
    (40, 32),
    (20, 48),
    (-17, 60),
    (-29, 71),
    (-21, 83),
    (-10, 92),
    (2, 106),
    (15, 130),
    (25, 148),
    (43, 162),
    (53, 169),
    (59, 180),
    (57, 192),
    (45, 205),
    (25, 220),
    (4, 233),
    (-15, 244),
    (-31, 250),
    (-39, 261),
    (-35, 273),
    (-14, 278),
    (5, 279),
    (27, 290),
    (40, 306),
    (45, 320),
    (55, 342),
]
GORGE = [
    (-53, -247),
    (-49, -235),
    (-35, -224),
    (-22, -213),
    (-12, -197),
    (-8, -185),
    (1, -179),
    (6, -168),
    (1, -157),
    (-7, -151),
    (-9, -141),
    (0, -135),
    (-3, -122),
    (-17, -113),
    (-20, -104),
    (-12, -93),
    (-17, -80),
    (-17, -62),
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
    (115, -218, 81),
    (107, -239, 88),
    (87, -243, 96),
    (62, -234, 102),
    (49, -245, 108),
    (63, -260, 116),
    (55, -274, 123),
    (32, -265, 130),
    (14, -270, 136),
    (13, -281, 141),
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


def shore_distance(x, z, outline):
    """Signed distance to a freehand closed shoreline, positive inside."""
    edge, _ = curve(outline, True)
    # Polygon rasterizers snap their vertices to pixels. Determine the sign at
    # the surveyed coordinates to sub-grid precision before applying the distance.
    precision = 12
    stamp = Image.new("L", (N * precision, N * precision))
    ImageDraw.Draw(stamp).polygon(
        [tuple(p) for p in (edge + 450) * (precision / STEP)], fill=1
    )
    dist = (
        cKDTree(edge).query(np.column_stack((x.ravel(), z.ravel())))[0].reshape(x.shape)
    )
    inside = np.asarray(stamp)[::precision, ::precision].astype(float)
    return dist * (2 * inside - 1)


def sculpt():
    axis = np.linspace(-450, 450, N)
    x, z = np.meshgrid(axis, axis)
    broad = noise(x, z, 48, 105)
    folds = noise(x, z, 21, 71)
    grit = noise(x, z, 8, 35)
    inland = shore_distance(x, z, COAST) + 2.1 * folds + 0.9 * grit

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
        (-408, 19, 26),
        (-361, 23, 33),
        (391, 39, 19),
        (356, 52, 20),
        (210, 366, 18),
        (-66, 377, 13),
        (-259, 295, 14),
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
    # The main arete and three descending rock ribs define the silhouette.
    # A lower saddle cuts the north face between the two seaward buttresses.
    crest = np.full_like(h, -100.0)
    for points, drop in [
        (
            [
                (-100, -319, 81),
                (-64, -310, 101),
                (-30, -307, 124),
                (1, -300, 138),
                (20, -290, 145),
                (43, -278, 131),
                (71, -269, 112),
                (98, -249, 87),
            ],
            0.82,
        ),
        ([(5, -300, 136), (-9, -319, 113), (-42, -330, 93), (-63, -345, 61)], 0.60),
        ([(30, -286, 139), (52, -306, 116), (77, -319, 87), (92, -340, 61)], 0.74),
        ([(-22, -304, 123), (-44, -279, 109), (-76, -253, 95), (-89, -222, 72)], 0.58),
    ]:
        dist, spine = distance_line(x + 1.1 * folds, z + 1.2 * grit, points)
        crest = np.maximum(crest, spine - drop * dist)
    summit = 1 - smooth(0.76, 1.3, footprint(x, z, 8, -289, 127, 72))
    crest += smooth(1, 14, np.hypot(x - 20, z + 290)) * (2.5 * folds + 1.55 * grit)
    h = mix(h, crest, summit)

    # Orchard shelves are discontinuous ledges that follow the east spur
    # around its nose. Intervening chutes expose the original hillside.
    for points, radius in [
        ([(148, -119, 68), (174, -131, 65), (201, -120, 62), (220, -95, 61)], 13),
        (
            [
                (192, -55, 47),
                (209, -71, 49),
                (230, -60, 48),
                (250, -37, 43),
                (276, -32, 39),
            ],
            16,
        ),
        ([(272, -104, 54), (280, -83, 49), (278, -58, 44)], 10),
        ([(164, -27, 34), (190, -40, 36), (211, -23, 30), (221, -9, 25)], 10),
    ]:
        d, grade = distance_line(x + 3 * folds, z + 3 * broad, points)
        h = mix(
            h,
            grade + 0.4 * grit,
            1 - smooth(0.28 * radius, radius * (1.6 + 0.28 * folds), d),
        )
    bench(260, 75, 33, 28, 4 + 0.045 * (260 - x) + 0.48 * folds)
    bench(124, -199, 62, 41, 75 + 0.10 * (x - 110) - 0.155 * (z + 200) + 0.48 * folds)
    water = np.zeros_like(h)
    thermal = np.full_like(h, -100.0)

    def pool(cx, cz, rx, rz, level, depth, rim):
        nonlocal h, water
        r = footprint(x + 1.6 * folds, z + 1.5 * broad, cx, cz, rx, rz)
        bowl = level - depth + (depth + rim) * smooth(0.15, 1.03, r)
        h = mix(h, bowl, 1 - smooth(0.95, 1.45, r))
        water = np.where(r < 1.09, level, water)

    for px, pz, rx, rz in [(-191, 280, 8, 5), (-202, 275, 7, 4), (-174, 284, 6, 4)]:
        pool(px, pz, rx, rz, 0.8, 1.2, 1)
    # The lake is a drowned oblique valley. Its west spur divides the rocky
    # north shore from an open gravel toe; the eastern outlet cuts a marsh flat.
    lake_edge = (
        shore_distance(
            x,
            z,
            [
                (-20, -96),
                (1, -83),
                (15, -80),
                (33, -65),
                (46, -53),
                (51, -39),
                (40, -24),
                (44, -9),
                (32, 1),
                (15, -8),
                (0, -16),
                (-20, -18),
                (-38, -25),
                (-62, -24),
                (-73, -36),
                (-64, -47),
                (-40, -47),
                (-22, -55),
                (-37, -64),
                (-48, -80),
                (-42, -89),
            ],
        )
        + 1.5 * grit
    )
    bed = (
        18
        - 6.4 * smooth(-0.3, 19, lake_edge)
        + 0.5 * folds
        + np.maximum(-lake_edge, 0) * 0.20
    )
    h = mix(h, bed, smooth(-19, -3, lake_edge))
    water = np.where(lake_edge > -2, 18, water)
    lake = 1 - lake_edge / 40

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
    width = (
        np.interp(
            z,
            [-20, 8, 26, 58, 82, 108, 130, 145, 172, 194, 220, 240, 264, 284, 305, 325],
            [7, 8, 18, 11, 6, 6, 4.1, 6, 12, 8, 18, 8, 11, 6, 15, 28],
        )
        + 1.15 * folds
    )
    river = channel(RIVER, stage, width, 1.7 - 1.50 * ford, 1.15, levee=True)
    # A gravel spit grows from the inside bank; the ford remains submerged.
    bar = np.exp(-(((x - 17 - 0.35 * (z - 220)) / 9) ** 2) - ((z - 218) / 14) ** 2)
    h += 0.14 * bar
    branch = [(49, 163), (62, 169), (67, 179), (63, 190), (53, 196)]
    channel(branch, stage, 2.9, 0.48, 0.65)
    channel(
        [(21, 286), (31, 284), (52, 289), (66, 301), (75, 323)],
        stage,
        4 + 6 * smooth(284, 323, z),
        1.1,
        0.8,
    )
    # An inland reed slough branches twice, then drains through the barrier
    # into the east inlet. Its upper tip lies below the 4 m marsh access bench.
    marsh_stage = np.interp(z, [54, 74, 96, 113, 134], [2.15, 1.6, 0.78, 0.30, 0])
    marsh = np.full_like(h, 1000.0)
    for line, width_m in [
        (
            [
                (247, 55),
                (248, 65),
                (259, 69),
                (272, 69),
                (277, 80),
                (269, 91),
                (273, 99),
                (287, 109),
                (299, 130),
            ],
            7,
        ),
        ([(244, 81), (253, 89), (262, 92), (272, 90)], 5),
        ([(282, 54), (288, 67), (282, 76), (277, 81)], 4),
    ]:
        d = channel(line, marsh_stage, width_m + 2 * folds, 1.25, 0.85)
        marsh = np.minimum(marsh, d)
    marsh_foot = [(224, 68, 6), (235, 73, 5.3), (249, 76, 4.7), (260, 75, 4)]
    bank_distance, bank_grade = distance_line(x, z, marsh_foot)
    h = mix(h, bank_grade + 0.06 * grit, 1 - smooth(2.6, 6.8, bank_distance))
    # Three major ledges separated by long low-gradient plunge pools.
    fall_stage = 18 + 0.043 * np.clip(-z - 81, 0, 143)
    for start, end, drop in [(110, 116, 9), (146, 151, 16), (184, 191, 19)]:
        fall_stage += drop * smooth(start, end, -z)
    fall_stage += 0.51 * np.clip(-z - 207, 0, 40)
    gorge, _ = distance_line(x, z, GORGE)
    flank = gorge * (0.19 + 0.07 * folds) + 0.010 * gorge**2
    # Widen the incised valley into its old glacial bowl at the lake.
    apron = 1 - smooth(29, 61, gorge)
    h = mix(
        h,
        np.minimum(h, fall_stage + flank),
        apron * smooth(-76, -96, z) * smooth(-256, -233, z),
    )
    lip = np.maximum.reduce([np.exp(-(((z + k) / 5) ** 2)) for k in (113, 148, 187)])
    plunge = np.maximum.reduce([np.exp(-(((z + k) / 8) ** 2)) for k in (104, 139, 177)])
    width = 4.5 + 6.9 * plunge + 1.15 * folds - 0.75 * lip - 2.1 * smooth(210, 247, -z)
    width = np.maximum(width, 2.5)
    gorge = channel(GORGE, fall_stage, width, 1.2 + 2.3 * plunge, 2.0)
    water = np.where((z < -248) & (gorge < 8), 0, water)
    # Some old gullies lie below the new spillway. Build their actual banks
    # back up to the wetted profile, including a rock sill around the source.
    ratio = gorge / width
    notch = 1.2 + 2.3 * plunge
    section = fall_stage - notch + (notch + 2.1) * smooth(0.16, 1.25, ratio)
    support = (1 - smooth(1.35, 3.4, ratio)) * smooth(-67, -82, z)
    h = mix(h, np.maximum(h, section), support)
    # Half-submerged basalt spurs interrupt the lip and rejoin the bank.
    # The exposed rocks divide each fall into a few uneven whitewater chutes.
    for px, pz, rx, rz, rise in [
        (-13, -187, 6, 4, 3.6),
        (-2, -183, 4, 5, 2.8),
        (-10, -148, 4, 6, 2.4),
        (-4, -150, 3, 3, 1.85),
        (-20, -115, 5, 5, 3.2),
        (-13, -112, 3, 3, 1.9),
        (-22, -103, 5, 4, 2.1),
        (-34, -220, 6, 5, 3.1),
        (-50, -246, 4, 5, 4.0),
        (-54, -241, 4, 5, 3.2),
        (-46, -236, 3.5, 4, 3.4),
        (-47, -228, 5, 3.5, 3.9),
        (-36, -228, 5, 4.5, 3.8),
        (-29, -216, 4.5, 6, 2.9),
        (-17, -208, 5.2, 4.5, 3.7),
        (-17, -197, 4, 6, 4.3),
        (-7, -192, 3, 3.5, 3.6),
        (4, -181, 4, 3, 2.6),
        (7, -157, 4, 4.7, 3.9),
        (-3, -154, 3, 4.3, 3.4),
        (-13, -119, 3.6, 5, 3.1),
        (-24, -111, 4.2, 5, 4.5),
    ]:
        r = footprint(x + 0.7 * grit, z + 0.45 * folds, px, pz, rx, rz)
        h += rise * (1 - smooth(0.18, 1.24, r)) * (0.2 + 0.8 * smooth(2, 4.5, gorge))
    trail = np.full_like(h, 1e4)
    for points in (COVE_PATH, PINE_PASS, NORTH_RIM, SWITCH, ASCENT):
        d, grade = distance_line(x, z, points)
        shoulder = np.clip(9 + 1.35 * abs(h - grade), 12, 34)
        weight = 1 - smooth(3.8, shoulder, d)
        if points is SWITCH:
            weight *= smooth(width + 2, width + 8, gorge)
        h = mix(h, grade + 0.09 * grit, weight)
        trail = np.minimum(trail, d)
    # Preserve the submerged thalweg through the rocky lips and trail shoulders.
    thalweg = (
        (1 - smooth(2.7, 5.3, gorge)) * smooth(-252, -245, z) * smooth(-58, -69, z)
    )
    h = mix(h, np.minimum(h, fall_stage - 0.8 - 1.5 * plunge), thalweg)

    def thermal_pool(outline, stage, depth):
        nonlocal h, water, thermal
        edge = shore_distance(x, z, outline) + 0.9 * grit
        lip = 1.25 + 0.23 * grit + 0.35 * np.exp(-(((edge + 2) / 2.4) ** 2))
        bed = stage + lip - (lip + depth) * smooth(-0.8, 5.5, edge)
        apron = smooth(-19, -6, edge) * (1 - smooth(-8, -3, thermal))
        h = mix(h, bed, apron * smooth(6, 10, trail))
        thermal = np.maximum(thermal, edge)
        water = np.where(edge > -1, stage, water)

    thermal_pool(
        [
            (140, -237),
            (154, -246),
            (173, -244),
            (189, -235),
            (185, -228),
            (165, -228),
            (154, -220),
            (139, -221),
        ],
        80.1,
        2.15,
    )
    thermal_pool(
        [
            (129, -207),
            (149, -215),
            (173, -215),
            (183, -208),
            (169, -198),
            (156, -199),
            (140, -190),
            (126, -191),
        ],
        76.3,
        1.8,
    )
    thermal_pool(
        [
            (100, -177),
            (113, -181),
            (129, -179),
            (146, -186),
            (156, -183),
            (147, -169),
            (133, -165),
            (105, -166),
        ],
        71.6,
        1.5,
    )

    return (
        x,
        z,
        h,
        water,
        {
            "inland": inland,
            "lake": lake,
            "lake_edge": lake_edge,
            "thermal": thermal,
            "marsh": marsh,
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

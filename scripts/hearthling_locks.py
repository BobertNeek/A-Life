"""Swept coat geometry shared by the Hearthling family and its distance meshes."""

import numpy as np


def locks():
    # Cubic paths in millimetres, moving from buried roots to free tips.
    # The two crest bones can lean in different directions in the same cut.
    yield (
        "crest",
        38,
        [(-81, 808, 73), (-65, 939, 188), (82, 798, 176), (171, 889, 109)],
    )
    yield (
        "crest",
        29,
        [(-100, 802, 82), (-74, 889, 177), (-30, 817, 202), (89, 801, 149)],
    )
    yield (
        "crest",
        44,
        [(-74, 819, 50), (-56, 946, 137), (72, 863, 142), (128, 955, 51)],
    )
    yield "crest", 39, [(-32, 827, 12), (56, 952, 98), (21, 905, 113), (47, 962, 28)]
    yield "crest", 31, [(-51, 846, 50), (-81, 936, 129), (-19, 898, 69), (-61, 963, 11)]
    yield (
        "crest",
        17,
        [(-43, 841, 77), (-11, 901, 193), (57, 804, 180), (170, 842, 135)],
    )
    yield (
        "crest",
        21,
        [(-111, 831, 56), (-54, 872, 188), (-54, 806, 188), (-97, 788, 135)],
    )
    for s in (-1, 1):
        # Carry the sweep over the back of the skull when the camera orbits.
        yield (
            "crest",
            38,
            [
                (s * 9, 832, 30),
                (s * 4, 927, -81),
                (s * 59, 827, -129),
                (s * 40, 759, -162),
            ],
        )
        yield (
            "crest",
            32,
            [
                (s * 46, 822, 36),
                (s * 65, 911, -80),
                (s * 95, 786, -163),
                (s * 116, 736, -126),
            ],
        )
        yield (
            "crest",
            24,
            [
                (s * 21, 849, 22),
                (s * 42, 941, -98),
                (s * 78, 826, -149),
                (s * 86, 792, -175),
            ],
        )
        for radius, points in [
            (32, [(28, 840, 68), (90, 875, 130), (128, 787, 166), (185, 827, 117)]),
            (25, [(89, 818, 76), (137, 866, 124), (164, 772, 135), (207, 803, 67)]),
            (22, [(107, 851, 62), (141, 877, 121), (182, 825, 98), (203, 857, 51)]),
        ]:
            yield "crest", radius, [(s * x, y, z) for x, y, z in points]
        # Tuck the beard roots behind the chin. Each layer bends over the
        # preceding one and ends in a soft hook, away from the sternum.
        for radius, points in [
            (36, [(15, 556, 100), (0, 499, 191), (91, 429, 169), (30, 380, 129)]),
            (37, [(32, 566, 109), (47, 492, 213), (121, 500, 153), (89, 394, 120)]),
            (32, [(80, 587, 82), (104, 478, 187), (164, 495, 123), (135, 425, 84)]),
            (33, [(115, 590, 86), (138, 497, 179), (194, 544, 90), (176, 450, 74)]),
            (28, [(112, 593, 52), (181, 556, 92), (191, 481, 74), (217, 493, 8)]),
            (28, [(9, 557, 104), (47, 494, 209), (105, 517, 172), (108, 463, 152)]),
            (24, [(48, 575, 85), (96, 515, 177), (135, 551, 148), (175, 492, 116)]),
        ]:
            yield "mane", radius, [(s * x, y, z) for x, y, z in points]
        for radius, points in [
            (23, [(90, 642, 95), (165, 662, 169), (204, 639, 112), (248, 664, 67)]),
            (20, [(101, 650, 94), (159, 642, 165), (204, 602, 99), (231, 623, 68)]),
            (14, [(112, 650, 85), (171, 628, 147), (177, 609, 107), (199, 593, 84)]),
        ]:
            yield "cheek", radius, [(s * x, y, z) for x, y, z in points]


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def sweep(points, radius, steps, sides):
    a, b, c, d = np.array(points, dtype=float)[:, None, :] * 0.001
    t = np.linspace(0, 1, steps + 1)[:, None]
    u = 1 - t
    center = u**3 * a + 3 * u**2 * t * b + 3 * u * t**2 * c + t**3 * d
    axis = normalized(u**2 * (b - a) + 2 * u * t * (c - b) + t**2 * (d - c))
    # Transport the frame along the curl, avoiding a flip as the hair turns
    # away from the viewer. Flatten each section into a curved blade.
    wide = np.empty_like(axis)
    wide[0] = normalized(np.cross(axis[0], [0, 0, 1]))
    for i in range(1, len(t)):
        wide[i] = normalized(wide[i - 1] - axis[i] * (wide[i - 1] @ axis[i]))
    thick = np.cross(axis, wide)
    phase = np.linspace(0, 1, sides + 1)[None, :, None]
    angle = phase * (2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    bulge = (0.42 + 0.63 * np.sin(np.pi * t)) * (1 - t**2.2) + 0.014
    radial = c * wide[:, None] + 0.61 * s * thick[:, None]
    pos = center[:, None] + radial * (bulge * radius * 0.001)[:, None]
    tangent = normalized(-s * wide[:, None] + 0.61 * c * thick[:, None])
    normal = normalized(np.cross(tangent, np.gradient(pos, axis=0)))
    # Weld the shading across the UV seam. The two tiny end rings are
    # closed with triangle fans using vertices already on the seam.
    grid = np.arange((steps + 1) * (sides + 1)).reshape(steps + 1, -1)
    start = grid[:-1, :-1, None]
    row = sides + 1
    faces = (start + [0, 1, row, 1, row + 1, row]).reshape(-1, 3)
    fan = np.arange(1, sides - 1)
    caps = np.stack((fan * 0, fan, fan + 1), axis=1)
    faces = np.concatenate((faces, caps[:, ::-1], caps + steps * row))
    uv = np.stack(np.broadcast_arrays(phase[..., 0], t), axis=-1)
    return tuple(a.reshape(-1, a.shape[-1]) for a in (pos, normal, tangent, uv, faces))


def sculpt_locks(doc, data, arr):
    """Append to the opaque skin, sharing its draw, armature and material."""
    q = next(p for p in doc["meshes"][0]["primitives"] if p["material"] == 0)
    a = q["attributes"]
    first = doc["accessors"][a["POSITION"]]["count"]
    hero = "TANGENT" in a
    if first < 2000:
        return data
    bones = [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]]
    parts = {k: [] for k in [*a, "indices"]}
    for kind, radius, points in locks():
        # Spend the same 616 mid-distance triangles on the silhouette of
        # 22 curls instead of 11 rounder ones. A global width cutoff threw
        # away both cheek ruffs and half the crown at the transition.
        if not hero and radius < {"crest": 31, "mane": 32, "cheek": 20}[kind]:
            continue
        p, n, tangent, uv, faces = sweep(
            points, radius, 12 if hero else 3, 9 if hero else 4
        )
        across, t = uv.T
        joint, w = skin_weights(bones, points, p, kind)
        # The first UV stays on a patch of smooth fur. The second carries
        # continuous root-to-tip and azimuth coordinates for strand shading.
        parts["POSITION"].append(p)
        parts["NORMAL"].append(n)
        if hero:
            parts["TANGENT"].append(np.column_stack((tangent, np.ones(len(p)))))
        parts["TEXCOORD_0"].append(
            np.column_stack((0.555 + across * 0.04, 0.41 + 0.035 * t))
        )
        band = {"crest": 4, "mane": 6, "cheek": 8}[kind]
        parts["TEXCOORD_1"].append(np.column_stack((-2 - t, band + across)))
        parts["JOINTS_0"].append(joint)
        parts["WEIGHTS_0"].append(w)
        parts["indices"].append((faces + first).reshape(-1, 1))
        first += len(p)
    return append_geometry(doc, data, arr, q, parts, first)


def skin_weights(bones, points, p, kind):
    y = p[:, 1]
    # Preserve a stable attachment across each section of a moving lock.
    # The dividing line between left and right controls follows the root.
    mix = np.clip(0.5 + points[0][0] / 330 + p[:, 0] * 2.75, 0, 1)
    strength = np.clip((y - 0.772) / 0.083, 0, 1)
    if kind == "mane":
        strength = np.clip((0.622 - y) / 0.097, 0, 1)
    strength = strength**2 * (3 - 2 * strength)
    joint = np.tile(
        [bones.index(k) for k in ("Locks.L", "Locks.R", "Head", "Mantle")],
        (len(p), 1),
    )
    w = np.zeros_like(joint, dtype=float)
    if kind == "mane":
        joint[:, 2] = bones.index("Neck")
        w[:, 3] = strength
    elif kind == "crest":
        w[:, 0], w[:, 1] = strength * mix, strength * (1 - mix)
    w[:, 2] = 1 - w.sum(1)
    return joint, w


def append_geometry(doc, data, arr, q, parts, first):
    a = q["attributes"]
    assert first < 65536
    for key, index in [*a.items(), ("indices", q["indices"])]:
        old = arr(doc, data, index)
        out = np.concatenate([old, *parts[key]]).astype(old.dtype)
        desc = doc["accessors"][index]
        view = doc["bufferViews"][desc["bufferView"]]
        view.update(byteOffset=len(data), byteLength=out.nbytes)
        desc.update(count=len(out))
        if key == "POSITION":
            desc.update(min=out.min(0).tolist(), max=out.max(0).tolist())
        data = data + out.tobytes()
    doc["buffers"][0]["byteLength"] = len(data)
    return data


def feather_brush(doc, data, arr, spine, curve):
    """Grow a broken contour from the brush itself, using its original weights."""
    primitives = doc["meshes"][0]["primitives"]
    q = next((p for p in primitives if p["material"] == 4), None)
    if q is None:
        return data
    a = next(p["attributes"] for p in primitives if p["material"] == 0)
    first = doc["accessors"][q["attributes"]["POSITION"]]["count"]
    rng = np.random.default_rng(673)
    phase = arr(doc, data, a["TEXCOORD_1"])[:, 0]
    idx = np.flatnonzero(phase > 0.035)
    p = arr(doc, data, a["POSITION"])
    # One root per surface location, including where the UV atlas splits it.
    idx = idx[np.unique(p[idx].round(5), axis=0, return_index=True)[1]]
    idx = rng.choice(idx, min(480, len(idx)), replace=False)
    count = len(idx)
    root = p[idx]
    start = phase[idx, None]
    center, axis = curve(spine, start[:, 0] * 12.6)
    axis = normalized(axis)
    outward = normalized(root - center)
    wide = normalized(np.cross(outward, axis))
    spread = rng.uniform(-0.22, 0.22, (count, 1))
    along = normalized(axis + wide * spread)
    reach = rng.uniform(0.038, 0.084, (count, 1)) * (1 - 0.51 * start)
    height = rng.uniform(0.014, 0.032, (count, 1))
    t = np.linspace(0, 1, 5)[None, :, None]
    mid = root[:, None] + (reach * along)[:, None] * t
    mid += outward[:, None] * (height[:, None] * (1 - (1 - t) ** 2) - 0.009)
    width = rng.uniform(0.008, 0.017, (count, 1))
    half = (wide * width)[:, None] * (1 - 0.63 * t**2)
    xyz = np.stack((mid - half, mid + half), axis=2).reshape(-1, 3)
    normals = normalized(outward - 0.18 * axis)
    tile = rng.integers(0, 16, (count, 1, 1))
    u = (tile % 4 + np.array([0.025, 0.975])) / 4
    v = (tile // 4 + 0.975 - 0.95 * t) / 4
    pigment = np.minimum(start[:, None] + reach[:, None] * t / 0.72, 1)
    shade = rng.uniform(0.088, 0.145, (count, 1))
    color = np.column_stack((shade, shade, shade, np.ones(count)))
    step = np.arange(count)[:, None, None] * 10 + np.arange(4)[None, :, None] * 2
    extra = {
        "POSITION": xyz,
        "NORMAL": normals.repeat(10, axis=0),
        "TANGENT": np.column_stack((wide, np.ones(count))).repeat(10, axis=0),
        "TEXCOORD_0": np.stack(np.broadcast_arrays(u, v), axis=-1).reshape(-1, 2),
        "TEXCOORD_1": np.column_stack((pigment.ravel(), np.full(count * 5, -3))).repeat(
            2, axis=0
        ),
        "COLOR_0": color.repeat(10, axis=0),
        "indices": (first + step + [0, 2, 1, 1, 2, 3]).reshape(-1, 1),
    }
    for k in ("JOINTS_0", "WEIGHTS_0"):
        extra[k] = arr(doc, data, a[k])[idx].repeat(10, axis=0)
    return append_geometry(
        doc, data, arr, q, {k: [v] for k, v in extra.items()}, first + len(xyz)
    )


def feather_locks(doc, data, arr):
    """Comb overlapping translucent fibres along the opaque curl surfaces."""
    q = next((p for p in doc["meshes"][0]["primitives"] if p["material"] == 4), None)
    if q is None:
        return data
    a = q["attributes"]
    first = doc["accessors"][a["POSITION"]]["count"]
    parts = {k: [] for k in [*a, "indices"]}
    bones = [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]]
    rng = np.random.default_rng(1864)
    steps, sides = 8, 16
    for kind, radius, points in locks():
        p, n, tan, _, _ = sweep(points, radius, steps, sides)
        # Each ribbon follows the section around a changing angle. Its root
        # stays buried in the curl, while the ends separate as it narrows.
        p, n, tan = [v.reshape(steps + 1, sides + 1, 3)[:, :-1] for v in (p, n, tan)]
        t = np.linspace(0, 1, steps + 1)[:, None, None]
        angles = np.arange(sides)[None, :, None] + rng.uniform(0, 1, (1, sides, 1))
        angles = angles + rng.uniform(-1.6, 1.6, (1, sides, 1)) * t
        index = np.floor(angles).astype(int)[:, :, 0]

        def gather(field, index=index, angles=angles):
            row = np.arange(steps + 1)[:, None]
            v = field[row, index % sides]
            return v + (angles % 1) * (field[row, (index + 1) % sides] - v)

        axis = normalized(gather(tan))
        normal = normalized(gather(n))
        mid = gather(p)
        along = normalized(np.gradient(mid, axis=0))
        fly = rng.uniform(0.15, 1.0, (1, sides, 1))
        mid += normal * (0.005 + t**2 * 0.010 * fly - 0.010 * (1 - t) ** 4)
        mid += along * t**3 * (0.004 + 0.021 * fly)
        mid += axis * (0.005 * np.sin(6 * t + angles) * t)
        width = radius * 0.001 * (0.36 + 0.26 * fly) * (1 - 0.81 * t**2)
        edge = axis * width
        xyz = np.stack((mid - edge, mid + edge), axis=2).reshape(-1, 3)
        step = np.arange(steps)[:, None] * sides * 2 + np.arange(sides)[None, :] * 2
        tri = step[:, :, None] + [0, 1, sides * 2, 1, sides * 2 + 1, sides * 2]
        parts["indices"].append(first + tri.reshape(-1, 1))
        first += len(xyz)
        parts["POSITION"].append(xyz)
        parts["NORMAL"].append(normal.reshape(-1, 3).repeat(2, axis=0))
        parts["TANGENT"].append(
            np.column_stack((axis.reshape(-1, 3).repeat(2, axis=0), np.ones(len(xyz))))
        )
        tile = rng.permutation(16)
        u = (tile[:, None] % 4 + np.array([0.025, 0.975])) / 4
        v = (tile[None, :, None] // 4 + 0.975 - t * 0.95) / 4
        parts["TEXCOORD_0"].append(
            np.stack(np.broadcast_arrays(u, v), axis=-1).reshape(-1, 2)
        )
        phase = np.repeat(t.ravel(), sides * 2)
        band = {"crest": 10, "mane": 12, "cheek": 14}[kind]
        parts["TEXCOORD_1"].append(np.column_stack((-2 - phase, band + phase)))
        parts["COLOR_0"].append(np.tile([0.27, 0.19, 0.13, 1.0], (len(xyz), 1)))
        joints, weights = skin_weights(bones, points, xyz, kind)
        parts["JOINTS_0"].append(joints)
        parts["WEIGHTS_0"].append(weights)
    return append_geometry(doc, data, arr, q, parts, first)

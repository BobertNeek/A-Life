"""Facial layers, soft furnishings and directionally skinned silhouette locks."""

import numpy as np
from build_hearthling_distance import attribute, components
from build_hearthling_groom import GROOM, smooth, uv_for
from build_hearthling_sculpt import (
    EYE_RADIUS,
    EYE_X,
    EYE_Y,
    EYE_Z,
    SOCKET_X,
    SOCKET_Y,
    Surface,
    angle_grid,
    cyl,
    lathe,
    rigid,
    socket_depth,
    surface,
    unit,
)
from PIL import Image, ImageFilter
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree


def eyes(lod, side):
    joint = 11 if side < 0 else 12
    center = np.array([side * EYE_X, EYE_Y, EYE_Z])
    radius = EYE_RADIUS
    eye = []
    for shell in (False, True):
        if shell and lod:
            continue
        n, s = (
            [(13, 32), (5, 11), (3, 7)] if not shell else [(7, 28), (2, 8), (0, 0)]
        )[lod]
        t, a = angle_grid(n, s)
        theta = t * (0.998 if shell else np.pi)
        xx = np.sin(theta) * np.cos(a)
        yy = np.sin(theta) * np.sin(a)
        zz = np.cos(theta)
        depth = radius * zz
        if shell:
            depth += 0.0007 + 0.0014 * np.cos(t * np.pi / 2) ** 2
        else:
            depth -= 0.008 * np.maximum(zz, 0) ** 5
        q = center + np.stack((radius * xx, radius * yy, depth), -1)
        uv = np.stack((0.5 + 0.5 * xx, 0.5 - 0.5 * yy), -1)
        eye.append(lathe("eye", 6 if shell else 4, q, uv, joint, n, s, q - center))
    return eye


def features(d, b, lod, skull):
    import fast_simplification

    p = skull.pos
    front = p[:, 2] > 0.005
    face = LinearNDInterpolator(p[front][:, :2], p[front, 2], fill_value=0.22)
    pieces = []
    for mi in (2, 5):
        primitive = d["meshes"][0]["primitives"][mi]
        att = primitive["attributes"]
        old = attribute(d, b, att["POSITION"])
        j = attribute(d, b, att["JOINTS_0"])
        w = attribute(d, b, att["WEIGHTS_0"])
        tri = attribute(d, b, primitive["indices"]).reshape(-1, 3)
        for v, f, ids in components(old, tri):
            if len(f) < 8:
                continue
            tag = {2: "nose", 5: "lid"}[mi]
            q = v.copy()
            if mi == 2:
                # Seat the nose leather on the new padded muzzle.
                q[:, 0] *= 1.11
                q[:, 1] = 1.485 + (q[:, 1] - 1.485) * 1.07
                q[:, 2] += float(face(0, 1.483)) - 0.416
            else:
                side = np.sign(np.mean(q[:, 0]))
                old_center = np.array([side * 0.2165, 1.607, 0.192])
                q = (q - old_center) * (EYE_RADIUS / 0.127) + [
                    side * EYE_X,
                    EYE_Y,
                    EYE_Z,
                ]
            budget = {2: (576, 52, 16), 5: (260, 28, 6)}[mi][lod]
            qq, ff = fast_simplification.simplify(
                q, f, target_count=min(budget, len(f)), agg=6
            )
            if not len(ff):
                continue
            _, near = cKDTree(q).query(qq)
            near = cKDTree(old[ids]).query(v[near])[1]
            if mi == 2:
                uv = np.c_[0.5 + qq[:, 0] / 0.145, (1.53 - qq[:, 1]) / 0.076]
            else:
                uv = (qq[:, [0, 1]] - qq[:, [0, 1]].min(0)) / np.maximum(
                    np.ptp(qq[:, [0, 1]], axis=0), 0.001
                )
            piece = surface(
                tag, mi, qq, ff, np.clip(uv, 0, 1), (j[ids[near]], w[ids[near]])
            )
            pieces.append(piece)
    # Smile and philtrum conform to the new muzzle in profile as well as from the front.
    for vertical in (False, True):
        bands = [27, 9, 5][lod] if not vertical else [11, 4, 2][lod]
        around = 5 if lod == 0 else 3
        grid, a = angle_grid(bands, around)
        x = 0 * grid if vertical else (grid - 0.5) * 0.332
        y = (
            1.431 + 0.046 * grid
            if vertical
            else 1.431 + 0.027 * (x / 0.166) ** 2 - 0.003 * np.exp(-((x / 0.043) ** 2))
        )
        z = face(np.stack((x, y), -1)) + 0.0033
        radius = (0.0028 if vertical else 0.0035) * (
            0.07 + 0.93 * np.sin(grid * np.pi) ** 0.55
        )
        q = np.stack(
            (
                x + radius * np.sin(a) if vertical else x,
                y if vertical else y + radius * np.sin(a),
                z + radius * np.cos(a),
            ),
            axis=-1,
        )
        c = np.stack((x, y, z), axis=-1)
        pieces.append(lathe("brow", 3, q, cyl(a, grid), 8, bands, around, q - c))
    return pieces


def linear(rgb):
    rgb = rgb / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def furnishings(parts, lod, elder=False):
    rng = np.random.default_rng(3571)
    coat = np.asarray(
        Image.open(GROOM / ("elder-albedo.png" if elder else "albedo.png"))
        .convert("RGB")
        .filter(ImageFilter.GaussianBlur(3))
    )
    pos = []
    tex = []
    idx = []
    joints = []
    weights = []
    tint = []
    norm = []
    fibers = []
    for part in parts:
        key = part.tag
        if part.mat != 0:
            continue
        v = part.pos
        f = part.faces
        centers = v[f].mean(1)
        x, y, z = centers.T
        area = np.linalg.norm(
            np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
        )
        if key == "head":
            cheek = (
                smooth(0.22, 0.39, abs(x))
                * (1 - smooth(1.63, 1.75, y))
                * smooth(1.25, 1.40, y)
            )
            crown = smooth(1.77, 1.95, y)
            mask = 1.6 * cheek + 1.8 * crown * (1 - smooth(0.08, 0.23, z))
            mask *= 1 - smooth(0.20, 0.35, z) * (
                1 - smooth(0.11, 0.19, np.hypot(np.abs(x) - 0.216, y - 1.607))
            )
            count = [430, 3, 1][lod]
        elif key == "ear":
            radial = np.linalg.norm(part.uv[f].mean(1) - 0.5, axis=1)
            mask = smooth(0.37, 0.46, radial)
            count = [104, 2, 1][lod]
        elif key == "earback":
            mask = 0.2 + smooth(
                0.28, 0.45, np.linalg.norm(part.uv[f].mean(1) - 0.5, axis=1)
            )
            count = [30, 0, 0][lod]
        elif key == "tail":
            mask = 0.4 + 1.2 * smooth(0.65, 1.31, y)
            count = [305, 3, 0][lod]
        elif key == "body":
            mask = 0.2 + 1.5 * smooth(0.85, 1.15, y) * (0.6 + smooth(0.03, 0.19, z))
            count = [130, 2, 0][lod] if y.max() > 1.38 else [132, 1, 0][lod]
        else:
            mask = smooth(0.10, 0.29, y)
            count = [78, 0, 0][lod]
        nearby = cKDTree(centers)
        face_normals = unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]))
        prob = area * mask
        if count == 0 or prob.sum() <= 0:
            continue
        for fi in rng.choice(len(f), count, p=prob / prob.sum()):
            corners = f[fi]
            bary = rng.uniform(size=2)
            if bary.sum() > 1:
                bary = 1 - bary
            bary = np.r_[bary, 1 - bary.sum()]
            root = bary @ v[corners]
            n = unit(bary @ part.norm[corners])
            x, y, z = root
            coords = part.uv[corners].copy()
            if (
                key in ("head", "body", "arm", "leg", "tail")
                and np.ptp(coords[:, 0]) > 0.5
            ):
                coords[coords[:, 0] < 0.5, 0] += 1
            uv = bary @ coords
            if key in ("head", "body", "arm", "leg", "tail"):
                uv[0] %= 1
            raw = uv_for(key, uv)
            col = linear(
                coat[
                    min(2047, int(raw[1] * 2048)), min(2047, int(raw[0] * 2048))
                ].astype(float)
            )
            if part.tint is not None:
                col *= bary @ part.tint[corners]
            skin = np.zeros(34)
            for weight, jj, ww in zip(
                bary, part.joints[corners], part.weights[corners]
            ):
                np.add.at(skin, jj, weight * ww)
            jj = np.argsort(-skin)[:4]
            ww = skin[jj]
            ww /= ww.sum()
            if key == "head":
                crown = y > 1.80
                direction = (
                    np.array([0.22 + 1.1 * x, -0.18, -0.97])
                    if crown
                    else np.array([np.sign(x) * 0.91, -0.57, -0.12])
                )
                length = rng.uniform(0.042, 0.081)
            elif key.startswith("ear"):
                direction = np.array([np.sign(x) * 0.83, 0.54, 0.11])
                length = rng.uniform(0.025, 0.046)
                if key == "ear":
                    col = col * 0.35 + linear(np.array([238.0, 211.0, 180.0])) * 0.65
            elif key == "tail":
                direction = np.array(
                    [
                        0.85 - max(0, y - 0.55) * 0.50,
                        0.25 + max(0, y - 0.50) * 1.6,
                        -0.21 + 0.26 * y,
                    ]
                )
                length = rng.uniform(0.063, 0.125)
            else:
                direction = np.array([x * (1.45 if key == "body" else 0.45), -1, -0.14])
                length = rng.uniform(0.038, 0.080) * (
                    1.24 if key == "body" and y > 1.05 else 1
                )
            tangent = unit(direction - n * np.dot(direction, n))
            if np.linalg.norm(tangent) < 0.95:
                continue
            across = unit(np.cross(n, tangent))
            bias = rng.uniform(-0.15, 0.15)
            width = length * rng.uniform(0.095, 0.19)

            def follow(distance, bend, t):
                # Follow the base coat around its curvature. Keep the tip close to
                # the skin even where a long tangent would leave the crown.
                guess = root + distance * tangent + bend * across
                nearest = nearby.query(guess)[1]
                ref = face_normals[nearest]
                along = np.dot(guess - centers[nearest], ref)
                push = np.clip(along, -0.007, 0.030) if np.dot(ref, n) > 0.30 else 0.0
                return guess - ref * push + n * (-0.0025 + 0.0078 * t)

            base = len(pos)
            slot = rng.integers(0, 4)
            for t, spread in ((0, 0.70), (0.49, 1.0), (1, 0.69)):
                cp = follow(length * t, bias * t * t * length, t)
                for side in (-1.0, 0.0, 1.0):
                    pos.append(
                        cp
                        + across * width * 0.5 * side * spread
                        - n * length * 0.008 * side**2
                    )
                    tex.append(
                        [
                            (slot % 2 + 0.50 + 0.47 * side) / 2,
                            (slot // 2 + 0.977 - 0.958 * t) / 2,
                        ]
                    )
                    norm.append(unit(n + 0.035 * across * side))
                    joints.append(jj)
                    weights.append(ww)
                    tint.append(np.minimum(1, col * (1.016 + 0.04 * t)))
            if not lod and rng.random() < (0.48 if key.startswith("ear") else 0.22):
                # Fine guard hairs bridge the broad underfur and the outer contour.
                curl = rng.uniform(-0.19, 0.19)
                length2 = length * rng.uniform(1.08, 1.27)
                basepos = []
                ftri = []
                for j, t2 in enumerate((0, 0.28, 0.62, 1.0)):
                    cp = follow(t2 * length2, length2 * curl * t2 * t2, t2)
                    half = (0.00082 if key.startswith("ear") else 0.00092) * (
                        1 - 0.96 * t2
                    )
                    basepos.extend((cp - across * half, cp + across * half))
                    if j:
                        ftri.extend(
                            (
                                (2 * j - 2, 2 * j + 1, 2 * j - 1),
                                (2 * j - 2, 2 * j, 2 * j + 1),
                            )
                        )
                colour = np.clip(col * 1.16 + 0.021, 0, 1)
                fibers.append(
                    Surface(
                        "whisker",
                        8,
                        np.array(basepos),
                        np.array(ftri),
                        np.tile(n, (8, 1)),
                        np.zeros((8, 2)),
                        np.tile(jj, (8, 1)),
                        np.tile(ww, (8, 1)),
                        np.tile(colour, (8, 1)),
                    )
                )
            for k in (0, 1, 3, 4):
                idx.extend(
                    (
                        (base + k, base + k + 4, base + k + 1),
                        (base + k, base + k + 3, base + k + 4),
                    )
                )
    if not pos:
        return []
    return [
        Surface(
            "cards",
            7,
            np.array(pos),
            np.array(idx),
            np.array(norm),
            np.array(tex),
            np.array(joints),
            np.array(weights),
            np.array(tint),
        ),
        *fibers,
    ]


def whiskers(skull, lod):
    if lod:
        return []
    p = skull.pos
    vis = p[:, 2] > 0.01
    face = LinearNDInterpolator(p[vis, :2], p[vis, 2], fill_value=0.32)
    out = []
    for side in (-1, 1):
        for i in range(5):
            x = side * (0.114 + 0.012 * i)
            y = 1.435 + i * 0.0105
            z = float(face(x, y))
            t, a = angle_grid(8, 4)
            c = np.stack(
                (
                    x + side * (0.216 + 0.015 * i) * t,
                    y + (-0.043 + i * 0.021) * t - (0.027 - i * 0.003) * t * t,
                    z + (0.07 + 0.01 * i) * t - 0.128 * t * t,
                ),
                -1,
            )
            radius = 0.00105 * (1 - t) + 0.00010
            q = c + radius[:, :, None] * np.stack((0 * t, np.cos(a), np.sin(a)), -1)
            out.append(lathe("whisker", 8, q, cyl(a, t), 8, 8, 4, q - c))
    return out


def orbital_details(skull, lod):
    if lod == 2:
        return []
    pieces = []
    sections = 51 if lod == 0 else 12
    for side in (-1, 1):
        a = np.arange(sections) * 2 * np.pi / sections
        verts = []
        faces = []
        color = []
        for row, t in enumerate((0.0, 0.28, 0.67, 1.0)):
            x = side * EYE_X + (SOCKET_X + 0.011 * t) * np.cos(a)
            y = (
                EYE_Y
                + 0.002
                + (SOCKET_Y + 0.013 * t) * np.sin(a)
                + side * 0.09 * SOCKET_X * np.cos(a)
            )
            z = socket_depth(x, y) + 0.00075
            z += 0.005 * np.sin(np.pi * t) * (0.6 + 0.4 * np.sin(a))
            verts.extend(np.c_[x, y, z])
            top = (np.sin(a) + 1) * 0.5
            edge = (1 - t) ** 2
            color.extend(
                np.ones((sections, 3))
                - (0.33 + 0.61 * top[:, None]) * edge * np.array([0.92, 1, 1])
            )
            if row:
                for j in range(sections):
                    k = (j + 1) % sections
                    i = (row - 1) * sections
                    faces.extend(
                        (
                            (i + j, i + k, i + k + sections),
                            (i + j, i + k + sections, i + j + sections),
                        )
                    )
        v = np.asarray(verts)
        uv = cyl(
            np.arctan2(v[:, 0], v[:, 2] + 0.006), np.clip((2.01 - v[:, 1]) / 0.76, 0, 1)
        )
        part = surface(
            "head", 0, v, faces, uv, rigid(len(v), 8), np.tile([0, 0, 1], (len(v), 1))
        )
        part.tint = np.asarray(color)
        pieces.append(part)
    return pieces

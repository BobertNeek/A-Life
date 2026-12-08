"""Rest-space anatomical surfaces. Coordinates are glTF metres (Y up, +Z forward)."""

from dataclasses import dataclass

import numpy as np
from build_hearthling_distance import attribute, components
from build_hearthling_groom import smooth
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree


@dataclass
class Surface:
    tag: str
    mat: int
    pos: np.ndarray
    faces: np.ndarray
    norm: np.ndarray
    uv: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    tint: np.ndarray | None = None


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rigid(n, j):
    joints = np.zeros((n, 4), np.uint8)
    joints[:, 0] = j
    weights = np.zeros((n, 4), np.float32)
    weights[:, 0] = 1
    return joints, weights


def normals(p, f):
    n = np.zeros_like(p, dtype=float)
    a = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for i in range(3):
        np.add.at(n, f[:, i], a)
    valid = np.linalg.norm(n, axis=1) > 1e-12
    if not valid.all() and valid.any():
        n[~valid] = n[valid][cKDTree(p[valid]).query(p[~valid])[1]]
    return unit(n)


def surface(tag, mat, p, f, uv, skin, outward=None):
    p = np.asarray(p, float)
    f = np.asarray(f, int).reshape(-1, 3)
    area = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    valid = np.linalg.norm(area, axis=1) > 1e-10
    f = f[valid]
    area = area[valid]
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    f = f[first]
    area = area[first]
    if outward is not None and np.sum(area * np.asarray(outward)[f].mean(1)) < 0:
        f = f[:, [0, 2, 1]]
    return Surface(tag, mat, p, f, normals(p, f), uv, *skin)


def lathe(tag, mat, p, uv, joint, n, s, out=None, skin=None):
    # Seam and poles are welded; UV unwrap is done per triangle at serialization.
    f = []
    for i in range(n):
        for j in range(s):
            a = i * s + j
            b = i * s + (j + 1) % s
            c = b + s
            d = a + s
            f.extend(((a, b, c), (a, c, d)))
    p = np.asarray(p).reshape(-1, 3)
    uv = np.asarray(uv).reshape(-1, 2)
    f = np.array(f)
    _, ix, inv = np.unique(
        np.round(p, 9), axis=0, return_index=True, return_inverse=True
    )
    ps = p[ix]
    sk = rigid(len(ps), joint) if skin is None else tuple(a[ix] for a in skin)
    result = surface(
        tag,
        mat,
        ps,
        inv[f],
        uv[ix],
        sk,
        None if out is None else out.reshape(-1, 3)[ix],
    )
    return result


def angle_grid(n, s):
    return np.meshgrid(
        np.linspace(0, 1, n + 1), 2 * np.pi * np.arange(s) / s - np.pi, indexing="ij"
    )


def cyl(a, v):
    return np.stack((a / (2 * np.pi) + 0.5, v), -1)


def head(lod):
    from scipy.spatial import Delaunay

    # Closed posterior rings meet a triangulated facial disk with explicit eye
    # apertures. The lip of each socket lies in front of the rotating lid.
    sectors, back_rings, step, eye_n = [
        (96, 16, 0.0195, 44),
        (28, 5, 0.089, 13),
        (16, 3, 0.16, 7),
    ][lod]
    center = 1.621
    ry = 0.367

    def width(y):
        return 0.445 + 0.029 * np.exp(-(((y - 1.495) / 0.111) ** 2))

    ang = 2 * np.pi * np.arange(sectors) / sectors
    edge_y = center + ry * np.sin(ang)
    edge = np.c_[width(edge_y) * np.cos(ang), edge_y]
    xs = np.arange(-0.45, 0.46, step)
    ys = np.arange(center - ry, center + ry, step)
    xx, yy = np.meshgrid(xs, ys)
    xx[1::2] += step * 0.5
    inner = np.c_[xx.ravel(), yy.ravel()]
    radial = lambda q: (q[:, 0] / width(q[:, 1])) ** 2 + ((q[:, 1] - center) / ry) ** 2
    inner = inner[radial(inner) < (1 - 0.72 * step / 0.385) ** 2]

    def rho(x, y):
        return np.sqrt(
            ((np.abs(x) - 0.2165) / 0.110) ** 2
            + ((y - 1.610 - ((np.abs(x) - 0.2165) * 0.09)) / 0.070) ** 2
        )

    inner = inner[rho(inner[:, 0], inner[:, 1]) > 1.57]
    eye_ang = np.arange(eye_n) * 2 * np.pi / eye_n
    pts = [edge, inner]
    for side in (-1, 1):
        for scale in (
            [1.0, 1.17, 1.47] if lod == 0 else [1.0, 1.46] if lod == 1 else [1.0]
        ):
            pts.append(
                np.c_[
                    side * 0.2165 + scale * 0.110 * np.cos(eye_ang),
                    1.610
                    + scale
                    * (0.070 * np.sin(eye_ang) + side * 0.0099 * np.cos(eye_ang)),
                ]
            )
    xy = np.vstack(pts)
    x, y = xy.T
    f = Delaunay(xy).simplices
    mean = xy[f].mean(1)
    f = f[rho(mean[:, 0], mean[:, 1]) >= (0.964 if lod < 2 else 0.89)]
    disk = np.sqrt(np.maximum(0, 1 - radial(xy)))
    z = -0.006 + 0.325 * disk
    front = 1 - smooth(0.295, 0.465, abs(x))
    muzzle = 0.102 * np.exp(
        -(((y - 1.445) / 0.096) ** 2) - (x / 0.225) ** 4
    ) + 0.071 * np.exp(-(((y - 1.458) / 0.061) ** 2) - ((abs(x) - 0.064) / 0.090) ** 2)
    z += front * muzzle
    dx = np.abs(x) - 0.2165
    dy = y - 1.607
    surface_z = (
        0.192 + np.sqrt(np.maximum(0.00003, 0.136**2 - dx * dx - dy * dy)) + 0.006
    )
    z += (surface_z - z) * (1 - smooth(1.03, 1.75, rho(x, y)))
    z = np.where(
        (rho(x, y) >= 0.995) & (dx * dx + dy * dy < 0.139**2),
        np.maximum(z, surface_z),
        z,
    )
    z[:sectors] = -0.006
    v = list(np.c_[x, y, z])
    fs = list(f)
    last = np.arange(sectors)
    for i in range(1, back_rings):
        phi = np.pi * 0.5 * i / back_rings
        scale = np.cos(phi)
        yy = center + (edge[:, 1] - center) * scale
        xx = width(yy) * np.cos(ang) * scale
        ring = np.c_[xx, yy, np.full(sectors, -0.006 - 0.320 * np.sin(phi))]
        ids = np.arange(len(v), len(v) + sectors)
        v.extend(ring)
        for j in range(sectors):
            k = (j + 1) % sectors
            fs.extend(((last[k], last[j], ids[j]), (last[k], ids[j], ids[k])))
        last = ids
    tip = len(v)
    v.append((0, center, -0.326))
    for j in range(sectors):
        fs.append((last[(j + 1) % sectors], last[j], tip))
    v = np.asarray(v)
    fs = np.asarray(fs)
    # A shallow swept forelock changes the curvature of the crown itself.
    x, y, z = v.T
    v[:, 1] += (
        0.027
        * np.exp(-(((x + 0.052) / 0.135) ** 2) - ((z - 0.016) / 0.16) ** 2)
        * smooth(1.78, 1.95, y)
    )
    uv = cyl(
        np.arctan2(v[:, 0], v[:, 2] + 0.006), np.clip((2.01 - v[:, 1]) / 0.76, 0, 1)
    )
    return surface("head", 0, v, fs, uv, rigid(len(v), 8))


def ears(lod, side):
    n, s = [(13, 46), (3, 13), (2, 8)][lod]
    controls = np.array(
        [
            [0.336, 1.745],
            [0.391, 1.842],
            [0.544, 1.952],
            [0.720, 2.112],
            [0.775, 2.154],
            [0.799, 2.091],
            [0.799, 1.975],
            [0.767, 1.831],
            [0.699, 1.720],
            [0.572, 1.658],
            [0.440, 1.638],
            [0.351, 1.662],
        ]
    )
    spline = CubicSpline(
        np.arange(len(controls) + 1),
        np.vstack((controls, controls[:1])),
        bc_type="periodic",
    )
    outline = spline(np.arange(s) * len(controls) / s)
    center = np.array([0.558, 1.824])
    result = []
    for back in (False, True):
        t, _a = angle_grid(n, s)
        rad = t
        xy = center + (outline[None, :, :] - center) * rad[:, :, None]
        baseline = -0.061 + (xy[:, :, 0] - 0.47) * 0.087
        z = baseline + (
            0.071 * np.sin(rad * np.pi * 0.91) ** 2 - 0.012 * (1 - rad) ** 2
            if not back
            else -0.087 * (1 - rad**2)
        )
        if not back:
            z -= 0.071 * np.sin(np.pi * 0.91) ** 2 * rad**8
        p = np.stack((xy[:, :, 0] * side, xy[:, :, 1], z), -1)
        # Atlas points follow the local polar frame; chart top points to the ear tip.
        angle = 2 * np.pi * np.arange(s) / s + np.pi * 0.95
        uv = np.stack(
            (0.5 + 0.49 * rad * np.cos(angle), 0.5 + 0.49 * rad * np.sin(angle)), -1
        )
        sk = rigid(p.shape[0] * p.shape[1], 9 if side < 0 else 10)
        w = smooth(0.34, 0.49, np.abs(p[:, :, 0])).ravel()
        sk[0][:, 1] = 8
        sk[1][:, 0] = w
        sk[1][:, 1] = 1 - w
        out = np.zeros_like(p)
        out[:, :, 2] = -1 if back else 1
        piece = lathe("earback" if back else "ear", 0, p, uv, 0, n, s, out, sk)
        # Use common shell normals on the curled outer rim to remove a lighting seam.
        rr = piece.uv - 0.5
        rim = smooth(0.43, 0.49, np.linalg.norm(rr, axis=1))
        axis = unit(
            np.stack(
                (
                    piece.pos[:, 0] - side * center[0],
                    piece.pos[:, 1] - center[1],
                    0 * rim,
                ),
                -1,
            )
        )
        piece.norm = unit(piece.norm * (1 - rim[:, None]) + axis * rim[:, None])
        result.append(piece)
    return result


def tail(lod):
    n, s = [(43, 36), (13, 10), (7, 7)][lod]
    t, a = angle_grid(n, s)
    keys = [0, 0.12, 0.33, 0.55, 0.74, 0.91, 1]
    centers = np.array(
        [
            [0, 0.554, -0.20],
            [0.168, 0.532, -0.460],
            [0.451, 0.659, -0.650],
            [0.700, 0.906, -0.714],
            [0.845, 1.174, -0.704],
            [1.032, 1.437, -0.677],
            [1.115, 1.58, -0.625],
        ]
    )
    path = PchipInterpolator(keys, centers)
    c = path(t)
    axis = unit(path.derivative()(t))
    across = unit(np.cross(axis, [0, 0, 1]))
    depth = unit(np.cross(axis, across))
    radius = PchipInterpolator(keys, [0, 0.147, 0.231, 0.278, 0.252, 0.138, 0])(t)
    r = radius[:, :, None]
    out = across * np.cos(a)[:, :, None] + 0.89 * depth * np.sin(a)[:, :, None]
    p = c + out * r
    sk = rigid(t.size, 23)
    b = np.interp(t.ravel(), [0, 0.16, 0.39, 0.66, 0.89, 1], [0, 1, 2, 3, 4, 4])
    k = np.floor(b).astype(int)
    w = b - k
    sk[0][:, 0] = 23 + k
    sk[0][:, 1] = np.minimum(27, 24 + k)
    sk[1][:, 1] = w
    sk[1][:, 0] = 1 - w
    return lathe("tail", 0, p, cyl(a, t), 0, n, s, out, sk)


def adjacency(p, f):
    a = f[:, [0, 1, 2]].ravel()
    b = f[:, [1, 2, 0]].ravel()
    n = len(p)
    graph = coo_matrix(
        (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)
    ).tocsr()
    graph.data[:] = 1
    return diags(1 / np.maximum(1, np.asarray(graph.sum(1)).ravel())) @ graph


def subdivide(p, f):
    e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, inv = np.unique(e, return_inverse=True, axis=0)
    # Project smooth edge midpoints with local curvature before the final relaxation.
    n = normals(p, f)
    delta = p[edges[:, 1]] - p[edges[:, 0]]
    mid = (
        p[edges].mean(1)
        + (
            (delta * n[edges[:, 0]]).sum(1)[:, None] * (-n[edges[:, 0]])
            + (delta * n[edges[:, 1]]).sum(1)[:, None] * n[edges[:, 1]]
        )
        * 0.11
    )
    u, v, w = (inv.reshape(-1, 3) + len(p)).T
    a, b, c = f.T
    return np.vstack((p, mid)), np.vstack(
        [np.c_[a, u, w], np.c_[u, b, v], np.c_[w, v, c], np.c_[u, v, w]]
    )


def fitted_skin(j, w, ids, dist):
    # Blend all joint channels at the contact rather than copying a single source weight.
    influence = 1 / np.maximum(dist, 0.00001) ** 2
    influence /= influence.sum(1)[:, None]
    weights = np.zeros((len(ids), 34))
    for k in range(ids.shape[1]):
        for c in range(4):
            np.add.at(
                weights,
                (np.arange(len(ids)), j[ids[:, k], c]),
                w[ids[:, k], c] * influence[:, k],
            )
    jj = np.argsort(-weights, axis=1)[:, :4]
    ww = np.take_along_axis(weights, jj, axis=1)
    return jj, ww / ww.sum(1)[:, None]


def neck_surface(v, f):
    """Slice away the former overlapping bib and bridge its boundary into the neck."""
    cut = 1.075
    verts = list(v)
    faces = []
    edgeverts = {}
    rim = []
    for tri in f:
        under = v[tri, 1] <= cut
        if under.all():
            faces.append(list(tri))
            continue
        if not under.any():
            continue
        polygon = []
        intersections = []
        for a, b in zip(tri, np.roll(tri, -1)):
            if v[a, 1] <= cut:
                polygon.append(a)
            if (v[a, 1] <= cut) == (v[b, 1] <= cut):
                continue
            key = (min(a, b), max(a, b))
            if key not in edgeverts:
                t = (cut - v[a, 1]) / (v[b, 1] - v[a, 1])
                edgeverts[key] = len(verts)
                verts.append(v[a] + t * (v[b] - v[a]))
            ix = edgeverts[key]
            polygon.append(ix)
            intersections.append(ix)
        faces.extend(
            [polygon[0], polygon[j], polygon[j + 1]] for j in range(1, len(polygon) - 1)
        )
        # Find the directed boundary edge so the rising bands continue its winding.
        for a, b in zip(polygon, np.roll(polygon, -1)):
            if a in intersections and b in intersections:
                rim.append((a, b))
    verts = np.array(verts)
    old = verts.copy()
    indices = np.unique(rim)
    angles = np.arctan2(verts[indices, 0], verts[indices, 2] - 0.012)
    for y, rx, rz, blend in [
        (1.10, 0.243, 0.19, 0.38),
        (1.14, 0.244, 0.192, 0.80),
        (1.20, 0.249, 0.191, 1),
        (1.27, 0.246, 0.183, 1),
        (1.35, 0.218, 0.172, 1),
        (1.415, 0.155, 0.138, 1),
    ]:
        points = np.c_[
            rx * np.sin(angles), np.full(len(indices), y), rz * np.cos(angles) + 0.012
        ]
        points[:, [0, 2]] = (
            old[indices][:, [0, 2]] * (1 - blend) + points[:, [0, 2]] * blend
        )
        nxt = dict(
            zip(np.unique(rim), np.arange(len(verts), len(verts) + len(indices)))
        )
        verts = np.vstack((verts, points))
        for a, b in rim:
            faces.extend(((b, a, nxt[a]), (b, nxt[a], nxt[b])))
        rim = [(nxt[a], nxt[b]) for a, b in rim]
    tip = len(verts)
    verts = np.vstack((verts, [0, 1.425, 0.012]))
    for a, b in rim:
        faces.append((b, a, tip))
    used, ij = np.unique(faces, return_inverse=True)
    return verts[used], ij.reshape(-1, 3).astype("i4")


def body(d, b, lod):
    import fast_simplification

    a = d["meshes"][0]["primitives"][0]["attributes"]
    p = attribute(d, b, a["POSITION"])
    f = attribute(d, b, d["meshes"][0]["primitives"][0]["indices"]).reshape(-1, 3)
    v, faces, ids = next(
        (v, fc, ids) for v, fc, ids in components(p, f) if v[:, 1].min() < 0.06
    )
    j = attribute(d, b, a["JOINTS_0"])[ids]
    w = attribute(d, b, a["WEIGHTS_0"])[ids]
    nearest = cKDTree(p[ids]).query(v)[1]
    j = j[nearest]
    w = w[nearest]
    joints = np.linalg.inv(
        attribute(d, b, d["skins"][0]["inverseBindMatrices"])
        .reshape(-1, 4, 4)
        .transpose(0, 2, 1)
    )[:, :3, 3]
    # Expand tissue transverse to each bone. Keep joint positions and finger/toe lengths.
    offset = np.zeros_like(v)
    indices = {
        17: (18, 0.27),
        18: (19, 0.34),
        20: (21, 0.27),
        21: (22, 0.34),
        28: (29, 0.22),
        29: (30, 0.34),
        31: (32, 0.22),
        32: (33, 0.34),
    }
    for bone, (end, amount) in indices.items():
        direction = unit(joints[end] - joints[bone])
        rel = v - joints[bone]
        radial = rel - (rel @ direction)[:, None] * direction
        mask = ((j == bone) * w).sum(1)
        offset += amount * radial * mask[:, None]
    torso = ((j >= 5) & (j <= 7)) * w
    core = torso.sum(1)
    offset[:, 0] += (
        core * v[:, 0] * (0.14 + 0.06 * np.exp(-(((v[:, 1] - 0.61) / 0.19) ** 2)))
    )
    offset[:, 2] += core * (v[:, 2] - 0.015) * 0.17
    v += offset
    y = v[:, 1].copy()
    rx = np.interp(
        y,
        [0.40, 0.50, 0.64, 0.78, 0.94, 1.06, 1.17, 1.27],
        [0.20, 0.30, 0.345, 0.333, 0.29, 0.255, 0.19, 0.13],
    )
    rz = np.interp(
        y,
        [0.40, 0.50, 0.64, 0.78, 0.94, 1.06, 1.17, 1.27],
        [0.15, 0.219, 0.27, 0.272, 0.235, 0.196, 0.156, 0.11],
    )
    distance = np.hypot(v[:, 0] / rx, (v[:, 2] - 0.012) / rz)
    factor = (
        1
        + (np.clip(1 / np.maximum(0.06, distance), 0.66, 1.5) - 1)
        * smooth(0.37, 0.57, y)
        * core
        * 0.92
    )
    v[:, 0] *= factor
    v[:, 2] = 0.012 + (v[:, 2] - 0.012) * factor
    v[:, 1] += 0.22 * smooth(1.0, 1.265, y) * core
    graph = adjacency(v, faces)
    for _ in range(7):
        lap = graph @ v - v
        strength = 0.10 + 0.4 * core * smooth(0.85, 1.02, v[:, 1])
        v += lap * strength[:, None]
    source = v.copy()
    v, faces = neck_surface(v, faces)
    v, faces = fast_simplification.simplify(
        v, faces, target_count=[3750, 935, 236][lod], agg=6
    )
    if lod == 0:
        v, faces = subdivide(v, faces)
    tree = cKDTree(source)
    dist, near = tree.query(v, k=4)
    skin = fitted_skin(j, w, near, dist)
    # Ease the outer paw away from the folded knee at the broad inherited
    # hand scale. Taper the correction through the forearm without moving a joint.
    influence = np.isin(skin[0], [19, 22]) + 0.32 * np.isin(skin[0], [18, 21])
    v[:, 0] += 0.016 * np.sign(v[:, 0]) * (influence * skin[1]).sum(1)
    n = normals(v, faces)
    dom = skin[0][np.arange(len(v)), skin[1].argmax(1)]
    tags = np.where((dom >= 17) & (dom <= 22), 1, np.where(dom >= 28, 2, 0))
    use = np.array([np.sum(tags[faces] == i, 1) for i in range(3)]).argmax(0)
    out = []
    for i, name in enumerate(("body", "arm", "leg")):
        ff = faces[use == i]
        idx, local = np.unique(ff, return_inverse=True)
        q = v[idx]
        x, y, z = q.T
        if i == 0:
            cx = 0
            cz = 0.015
            vv = (1.37 - y) / 1.02
        elif i == 1:
            cx = np.sign(x) * np.interp(
                y, [0.54, 0.71, 0.86, 1.10], [0.47, 0.49, 0.45, 0.27]
            )
            cz = np.interp(y, [0.54, 0.71, 0.86, 1.10], [0.19, 0.15, 0.06, -0.035])
            vv = (1.12 - y) / 0.58
        else:
            cx = np.sign(x) * np.interp(
                y, [0, 0.13, 0.37, 0.60], [0.212, 0.226, 0.267, 0.194]
            )
            cz = np.interp(y, [0, 0.13, 0.37, 0.60], [0.14, 0.056, -0.058, -0.074])
            vv = (0.59 - y) / 0.52
        uv = cyl(np.arctan2(x - cx, z - cz), np.clip(vv, 0, 1))
        # Paint macro markings in rest space so they traverse chart and joint boundaries.
        bib = (
            smooth(0.015, 0.16, z)
            * (
                1
                - smooth(
                    0.79,
                    1.04,
                    np.abs(x) / (0.30 - 0.095 * np.exp(-(((y - 0.53) / 0.12) ** 2))),
                )
            )
            * smooth(0.39, 0.59, y)
        )
        tint = (
            np.array([172.0, 92.0, 44.0])
            + (np.array([233.0, 210.0, 177.0]) - [172.0, 92.0, 44.0]) * bib[:, None]
        )
        arm = ((skin[0][idx] >= 17) & (skin[0][idx] <= 22)) * skin[1][idx]
        cuff = arm.sum(1) * smooth(0.89, 0.718, y)
        tint += (np.array([80.0, 54.0, 42.0]) - tint) * cuff[:, None]
        sock = smooth(0.245, 0.115, y)
        tint += (np.array([227.0, 206.0, 174.0]) - tint) * sock[:, None]
        ratio = np.clip(tint / np.array([244.0, 239.0, 229.0]), 0, 1) ** 2.2
        out.append(
            Surface(
                name,
                0,
                q,
                local.reshape(-1, 3),
                n[idx],
                uv,
                skin[0][idx],
                skin[1][idx],
                ratio,
            )
        )
    return out

"""Rest-space anatomical surfaces. Coordinates are glTF metres (Y up, +Z forward)."""

from dataclasses import dataclass

import numpy as np
from build_hearthling_distance import attribute, components
from build_hearthling_groom import body_pigment, smooth, torso_atlas_weight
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


# Geometric eye centers are independent of the frozen animation pivots.
EYE_X = 0.158
EYE_Y = 1.606
EYE_Z = 0.190
EYE_RADIUS = 0.134
SOCKET_X = 0.104
SOCKET_Y = 0.078

# Anterior surface of the cub on the midsagittal plane. Short tangent
# transitions define the nasal tip, paired pads, stop and brow.
_SAGITTAL_DEPTH = PchipInterpolator(
    [
        1.26,
        1.30,
        1.34,
        1.38,
        1.40,
        1.42,
        1.44,
        1.46,
        1.48,
        1.50,
        1.52,
        1.54,
        1.56,
        1.58,
        1.61,
        1.64,
        1.67,
        1.70,
        1.74,
        1.78,
        1.83,
        1.90,
        1.96,
        1.99,
    ],
    [
        0.245,
        0.280,
        0.346,
        0.407,
        0.456,
        0.487,
        0.510,
        0.522,
        0.524,
        0.514,
        0.494,
        0.461,
        0.429,
        0.406,
        0.380,
        0.365,
        0.351,
        0.338,
        0.315,
        0.291,
        0.257,
        0.207,
        0.124,
        0.0,
    ],
)


def profile_sculpt(points):
    x, y, z = points.T
    shaped = points.copy()
    # A protected annulus provides an identical seat for the moving eyelids.
    orbit = socket_radius(x, y)
    pad = (
        smooth(0.13, 0.28, z)
        * (1 - smooth(0.22, 0.37, np.abs(x)))
        * smooth(1.015, 1.45, orbit)
    )
    central = _SAGITTAL_DEPTH(np.clip(y, 1.26, 1.99)) * np.sqrt(
        np.maximum(0.2, 1 - (x / 0.59) ** 2)
    )
    central += (
        0.012
        * (1 - np.exp(-((x / 0.066) ** 2)))
        * np.exp(-(((y - 1.467) / 0.060) ** 2))
    )
    reference = face_depth(x, y)
    reference += (
        0.033
        * np.exp(-((x / 0.128) ** 2) - ((y - 1.395) / 0.052) ** 2)
        * smooth(0.10, 0.21, reference)
    )
    shaped[:, 2] += (
        pad
        * smooth(1.26, 1.385, y)
        * (1 - smooth(1.94, 1.99, y))
        * (central - reference)
    )
    lips = (
        smooth(0.255, 0.445, z)
        * (1 - smooth(1.57, 1.67, y))
        * smooth(1.23, 1.36, y)
        * pad
    )
    shaped[:, 0] += 0.14 * x * lips
    shaped[:, 1] += (0.33 * (y - 1.49) - 0.005) * lips

    # Seat the top of the crown and the pinnae on a rearward-sloping skull.
    crown = smooth(1.735, 1.99, y)
    shaped[:, 1] -= 0.025 * crown
    shaped[:, 2] -= 0.024 * crown
    pinna = smooth(0.24, 0.39, np.abs(x)) * smooth(1.76, 1.94, y)
    shaped[:, 2] -= 0.38 * (np.abs(x) - 0.395) * pinna
    rear = smooth(0.035, 0.25, -z) * (1 - smooth(0.355, 0.49, -z))
    shaped[:, 2] += rear * (
        0.047 * np.exp(-(((y - 1.29) / 0.112) ** 2))
        - 0.064 * np.exp(-(((y - 1.69) / 0.205) ** 2))
    )

    # Carry the breast forward between the forelegs and ease the belly into it.
    sternum = (1 - smooth(0.21, 0.38, np.abs(x))) * smooth(0.055, 0.205, z)
    shaped[:, 2] += (
        sternum
        * (
            0.081 * np.exp(-(((y - 1.035) / 0.194) ** 2))
            - 0.032 * np.exp(-(((y - 0.663) / 0.170) ** 2))
        )
        * smooth(0.37, 0.51, y)
        * (1 - smooth(1.25, 1.36, y))
    )
    return shaped


def conform_profile(points, normals):
    # Apply one spatial map to skin, groom roots/tips and facial attachments.
    # The inverse transpose also carries the original smooth, transferred coat
    # normals through the change of curvature.
    points = points.astype(np.float64)
    step = 0.00005
    jacobian = np.stack(
        [
            (profile_sculpt(points + d) - profile_sculpt(points - d)) / (2 * step)
            for d in np.eye(3) * step
        ],
        axis=-1,
    )
    if np.any(np.linalg.det(jacobian) <= 0):
        raise ValueError("Profile sculpt folded a surface")
    normal = np.linalg.solve(jacobian.transpose(0, 2, 1), normals[..., None])[..., 0]
    return profile_sculpt(points), unit(normal)


def socket_depth(x, y):
    dx = np.abs(x) - EYE_X
    dy = y - EYE_Y
    return (
        EYE_Z
        + np.sqrt(np.maximum(0.00003, (EYE_RADIUS + 0.008) ** 2 - dx * dx - dy * dy))
        + 0.004
    )


def socket_radius(x, y):
    return np.sqrt(
        ((np.abs(x) - EYE_X) / SOCKET_X) ** 2
        + ((y - (EYE_Y + 0.002) - ((np.abs(x) - EYE_X) * 0.09)) / SOCKET_Y) ** 2
    )


def face_depth(x, y):
    disk = np.sqrt(
        np.maximum(0, 1 - (x / 0.493) ** 2 - np.abs((y - 1.618) / 0.371) ** 2.65)
    )
    z = -0.006 + 0.325 * disk
    front = 1 - smooth(0.295, 0.465, abs(x))
    cushion = 0.119 * np.exp(-(((y - 1.477) / 0.108) ** 2) - (x / 0.214) ** 4)
    pads = 0.080 * np.exp(
        -(((y - 1.474) / 0.070) ** 2) - ((abs(x) - 0.083) / 0.103) ** 2
    )
    jowls = 0.059 * np.exp(
        -(((abs(x) - 0.298) / 0.122) ** 2) - ((y - 1.511) / 0.108) ** 2
    )
    z += front * (cushion + pads) + disk * jowls
    surface_z = socket_depth(x, y)
    r = socket_radius(x, y)
    z += (surface_z - z) * (1 - smooth(1.0, 1.72, r))
    dx = np.abs(x) - EYE_X
    z = np.where(
        (r >= 0.995) & (dx * dx + (y - EYE_Y) ** 2 < (EYE_RADIUS + 0.011) ** 2),
        np.maximum(z, surface_z),
        z,
    )
    return z


def head(lod):
    from scipy.spatial import Delaunay

    # Closed posterior rings meet a triangulated facial disk with explicit eye
    # apertures. The lip of each socket lies in front of the rotating lid.
    sectors, back_rings, step, eye_n = [
        (96, 14, 0.0206, 44),
        (28, 5, 0.089, 13),
        (16, 3, 0.16, 7),
    ][lod]
    center = 1.618
    ry = 0.371
    rx = 0.493

    def width(y):
        # Broad frontal bone and full lower jowls, with a continuous curvature
        # through the temple. This is a rounded coronal section of the skull.
        h = np.clip(np.abs((y - center) / ry), 0, 1)
        return rx * np.sqrt(np.maximum(0, 1 - h**2.65))

    ang = 2 * np.pi * np.arange(sectors) / sectors
    edge_y = center + ry * np.sin(ang)
    edge = np.c_[width(edge_y) * np.sign(np.cos(ang)), edge_y]
    xs = np.arange(-0.56, 0.57, step)
    ys = np.arange(center - ry, center + ry, step)
    xx, yy = np.meshgrid(xs, ys)
    xx[1::2] += step * 0.5
    inner = np.c_[xx.ravel(), yy.ravel()]
    radial = lambda q: (q[:, 0] / rx) ** 2 + np.abs((q[:, 1] - center) / ry) ** 2.65
    inner = inner[radial(inner) < (1 - 0.72 * step / 0.385) ** 2]

    inner = inner[socket_radius(inner[:, 0], inner[:, 1]) > 1.57]
    eye_ang = np.arange(eye_n) * 2 * np.pi / eye_n
    pts = [edge, inner]
    # Independent centerline samples keep the bridge smooth between the two
    # orbital loops, including where the coarse rings almost touch.
    centerline = np.linspace(1.354, 1.84, [37, 16, 10][lod])
    pts.append(np.c_[np.zeros_like(centerline), centerline])
    if lod:
        # Anchor the two muzzle pads even at the coarsest sampling distance.
        pts.append(
            np.array(
                [
                    [0, 1.483],
                    [0, 1.432],
                    [-0.081, 1.474],
                    [0.081, 1.474],
                    [-0.160, 1.458],
                    [0.160, 1.458],
                    [-0.263, 1.475],
                    [0.263, 1.475],
                ]
            )
        )
    for side in (-1, 1):
        for scale in (
            [1.0, 1.17, 1.47] if lod == 0 else [1.0, 1.46] if lod == 1 else [1.0]
        ):
            pts.append(
                np.c_[
                    side * EYE_X + scale * SOCKET_X * np.cos(eye_ang),
                    (EYE_Y + 0.002)
                    + scale
                    * (
                        SOCKET_Y * np.sin(eye_ang)
                        + side * 0.09 * SOCKET_X * np.cos(eye_ang)
                    ),
                ]
            )
    xy = np.vstack(pts)
    x, y = xy.T
    f = Delaunay(xy).simplices
    mean = xy[f].mean(1)
    f = f[socket_radius(mean[:, 0], mean[:, 1]) >= (0.964 if lod < 2 else 0.89)]
    z = face_depth(x, y)
    z[:sectors] = -0.006
    v = list(np.c_[x, y, z])
    fs = list(f)
    last = np.arange(sectors)
    for i in range(1, back_rings):
        phi = np.pi * 0.5 * i / back_rings
        scale = np.cos(phi)
        yy = center + (edge[:, 1] - center) * scale
        xx = edge[:, 0] * scale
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
    # Broad paired whisker pads sit above a short soft chin.
    x, y, z = v.T
    v[:, 2] += (
        0.033
        * np.exp(-((x / 0.128) ** 2) - ((y - 1.395) / 0.052) ** 2)
        * smooth(0.10, 0.21, z)
    )
    uv = cyl(
        np.arctan2(v[:, 0], v[:, 2] + 0.006), np.clip((2.01 - v[:, 1]) / 0.76, 0, 1)
    )
    return surface("head", 0, v, fs, uv, rigid(len(v), 8))


def ears(lod, side):
    n, s = [(13, 46), (3, 13), (2, 8)][lod]
    controls = np.array(
        [
            [0.247, 1.790],
            [0.259, 1.901],
            [0.315, 1.962],
            [0.408, 2.017],
            [0.508, 2.062],
            [0.562, 2.058],
            [0.580, 2.014],
            [0.568, 1.942],
            [0.549, 1.861],
            [0.496, 1.796],
            [0.399, 1.761],
            [0.301, 1.762],
        ]
    )
    spline = CubicSpline(
        np.arange(len(controls) + 1),
        np.vstack((controls, controls[:1])),
        bc_type="periodic",
    )
    outline = spline(np.arange(s) * len(controls) / s)
    center = np.array([0.432, 1.910])
    result = []
    for back in (False, True):
        t, _a = angle_grid(n, s)
        rad = t
        xy = center + (outline[None, :, :] - center) * rad[:, :, None]
        baseline = 0.033 + (xy[:, :, 0] - 0.40) * 0.10
        z = baseline + (
            0.061 * np.sin(rad * np.pi * 0.73) ** 2 - 0.035 * (1 - rad) ** 2
            if not back
            else -0.087 * (1 - rad**2)
        )
        if not back:
            z -= 0.061 * np.sin(np.pi * 0.73) ** 2 * rad**8
        p = np.stack((xy[:, :, 0] * side, xy[:, :, 1], z), -1)
        # Atlas points follow the local polar frame; chart top points to the ear tip.
        angle = 2 * np.pi * np.arange(s) / s + np.pi * 0.95
        uv = np.stack(
            (0.5 + 0.49 * rad * np.cos(angle), 0.5 + 0.49 * rad * np.sin(angle)), -1
        )
        sk = rigid(p.shape[0] * p.shape[1], 9 if side < 0 else 10)
        w = smooth(1.766, 1.91, p[:, :, 1]).ravel()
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
    radius = PchipInterpolator(keys, [0, 0.163, 0.263, 0.316, 0.289, 0.158, 0])(t)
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


def section(vertices, faces, height, upper, plane=(0, 2)):
    """Cut a skinned surface at a plane, retaining one ordered attachment loop."""
    level = vertices[:, 1] - height if np.isscalar(height) else height
    side = level > 0 if upper else level < 0
    mesh = list(vertices)
    kept = list(faces[side[faces].all(1)])
    splits = {}
    boundary = {}
    for face in faces[side[faces].any(1) & ~side[faces].all(1)]:
        polygon, ends = [], []
        for a, b in zip(face, np.roll(face, -1)):
            if side[a]:
                polygon.append(a)
            if side[a] == side[b]:
                continue
            edge = tuple(sorted((a, b)))
            if edge not in splits:
                t = level[a] / (level[a] - level[b])
                splits[edge] = len(mesh)
                mesh.append(vertices[a] + t * (vertices[b] - vertices[a]))
            polygon.append(splits[edge])
            ends.append(splits[edge])
        a, b = ends
        boundary.setdefault(a, []).append(b)
        boundary.setdefault(b, []).append(a)
        kept.extend((polygon[0], i, j) for i, j in zip(polygon[1:], polygon[2:]))
    mesh = np.asarray(mesh)
    start = min(boundary, key=lambda i: abs(mesh[i, 0]) + max(0, mesh[i, 2]))
    order = [start]
    while True:
        prev = order[-2] if len(order) > 1 else None
        nxt = next(i for i in boundary[order[-1]] if i != prev)
        if nxt == start:
            break
        order.append(nxt)
    if len(order) != len(boundary):
        raise ValueError(("Expected one attachment loop", len(order), len(boundary)))
    order = np.array(order)
    projected = mesh[order][:, plane]
    projected -= projected.mean(0)
    angles = np.unwrap(np.arctan2(projected[:, 0], projected[:, 1]))
    if angles[-1] < angles[0]:
        order = order[np.r_[0, np.arange(len(order) - 1, 0, -1)]]
    ids, faces = np.unique(kept, return_inverse=True)
    return mesh[ids], faces.reshape(-1, 3), np.searchsorted(ids, order)


def belly_surface(vertices, faces):
    """Replace the old central fur folds with one rounded, continuous breast."""
    x, y, z = vertices.T
    r = np.hypot(x / 0.36, (y - 0.675) / 0.365)
    cut = 0.085 + 0.43 * smooth(0.62, 1.13, r)
    verts, kept, rim = section(vertices, faces, z - cut, False, (0, 1))
    boundary = verts[rim]
    center = np.array([0.0, 0.672])

    def depth(xy):
        x, y = xy.T
        rx = np.interp(
            y,
            [0.32, 0.45, 0.62, 0.76, 0.95, 1.04],
            [0.22, 0.327, 0.397, 0.383, 0.322, 0.300],
        )
        rz = np.interp(
            y,
            [0.32, 0.45, 0.62, 0.76, 0.95, 1.04],
            [0.19, 0.254, 0.323, 0.321, 0.261, 0.240],
        )
        return 0.017 + rz * np.sqrt(np.maximum(0.045, 1 - (x / rx) ** 2))

    residual = boundary[:, 2] - depth(boundary[:, :2])
    built = list(verts)
    patch = []
    prior = rim
    for t in (0.93, 0.82, 0.68, 0.52, 0.36, 0.19):
        xy = center + (boundary[:, :2] - center) * t
        q = np.c_[xy, depth(xy) + residual * smooth(0.66, 1, t)]
        nxt = np.arange(len(built), len(built) + len(q))
        for a, b, c, d in zip(prior, np.roll(prior, -1), np.roll(nxt, -1), nxt):
            patch.extend(((a, b, c), (a, c, d)))
        built.extend(q)
        prior = nxt
    last = len(built)
    built.append([*center, depth(center[None, :])[0]])
    patch.extend((a, b, last) for a, b in zip(prior, np.roll(prior, -1)))
    built = np.array(built)
    patch = np.array(patch)
    cross = np.cross(
        built[patch[:, 1]] - built[patch[:, 0]], built[patch[:, 2]] - built[patch[:, 0]]
    )
    if cross[:, 2].sum() < 0:
        patch = patch[:, [0, 2, 1]]
    return built, np.vstack((kept, patch))


def radial_profile(v, f, y, angles):
    """Measure the outer coat in horizontal cross-section at each longitude."""
    tri = v[f]
    tri = tri[(tri[:, :, 1].min(1) < y) & (tri[:, :, 1].max(1) > y)]
    other = np.roll(tri, -1, axis=1)
    mask = (tri[:, :, 1] < y) != (other[:, :, 1] < y)
    a, b = tri[mask], other[mask]
    points = a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
    seg = points[:, [0, 2]].reshape(-1, 2, 2)
    start = seg[:, 0]
    edge = seg[:, 1] - start
    ray = np.stack((np.sin(angles), np.cos(angles)), 1)[:, None, :]

    def det(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    with np.errstate(divide="ignore", invalid="ignore"):
        denom = det(ray, edge)
        radius = det(start, edge) / denom
        along = det(start, ray) / denom
    radius = np.where((along >= 0) & (along <= 1) & (radius > 0), radius, -1).max(1)
    if (radius < 0).any():
        raise ValueError(("Open donor silhouette", y))
    return radius


def attach_throat(v, faces, loop, skin, skull, lod, source, source_faces):
    """Bridge chest to jaw with shared edge positions, normals and skin weights."""
    from scipy.ndimage import gaussian_filter1d

    cut = 0.9571
    top_v, top_f, top_loop = section(skull.pos, skull.faces, 1.383, True)
    count = [64, 21, 11][lod]
    # Uniform angular sampling prevents folding on either side of the neck.
    angles = np.linspace(-np.pi, np.pi, count, endpoint=False) + 1.0e-5
    direction = np.stack((np.sin(angles), np.cos(angles)), 1)

    def perimeter(q):
        lengths = np.linalg.norm((np.roll(q, -1, axis=0) - q)[:, [0, 2]], axis=1)
        return np.r_[0, np.cumsum(lengths[:-1])] / lengths.sum()

    low = v[loop]
    high = top_v[top_loop]
    levels = [0.928, cut, 1.023, 1.082, 1.145, 1.206, 1.259, 1.318, 1.383, 1.404]
    radii = []
    for y in levels[:6]:
        raw = radial_profile(source, source_faces, y, angles)
        # Follow the deltoid and shoulder blade, smoothing the old breast folds.
        raw = gaussian_filter1d(raw, max(0.36, count * 0.017), mode="wrap")
        neck = 1 / np.sqrt(
            (direction[:, 0] / 0.300) ** 2 + (direction[:, 1] / 0.225) ** 2
        )
        radii.append(raw + smooth(1.04, 1.21, y) * np.maximum(0, neck - raw))
    for y, rx, rz in [(1.259, 0.327, 0.242), (1.318, 0.375, 0.275)]:
        radii.append(
            1 / np.sqrt((direction[:, 0] / rx) ** 2 + (direction[:, 1] / rz) ** 2)
        )
    for y in levels[-2:]:
        radii.append(radial_profile(skull.pos, skull.faces, y, angles))
    interp = PchipInterpolator(levels, np.array(radii), axis=0)
    ys = np.linspace(cut, 1.383, [14, 7, 5][lod])[1:-1]
    bands = np.stack(
        [
            np.c_[
                direction[:, 0] * interp(y),
                np.full(count, y),
                direction[:, 1] * interp(y),
            ]
            for y in ys
        ]
    )
    base = len(v)
    verts = np.vstack([v, bands.reshape(-1, 3), top_v])
    head_start = base + bands.shape[0] * count
    all_faces = list(faces)
    last = loop
    last_phase = perimeter(low)

    def stitch(a, ua, b, ub):
        i = j = 0
        while i < len(a) or j < len(b):
            sa = ua[i + 1] if i + 1 < len(a) else (1 if i < len(a) else 2)
            sb = ub[j + 1] if j + 1 < len(b) else (1 if j < len(b) else 2)
            if sa <= sb:
                all_faces.append((a[i % len(a)], a[(i + 1) % len(a)], b[j % len(b)]))
                i += 1
            else:
                all_faces.append((a[i % len(a)], b[(j + 1) % len(b)], b[j % len(b)]))
                j += 1

    for i in range(len(bands)):
        this = base + i * count + np.arange(count)
        this_phase = perimeter(bands[i])
        stitch(last, last_phase, this, this_phase)
        last, last_phase = this, this_phase
    stitch(last, last_phase, head_start + top_loop, perimeter(high))
    all_faces = np.array(all_faces)
    allnorm = normals(verts, np.vstack((all_faces, head_start + top_f)))
    # Upper ring is identical to the jaw in each pose; the lower ring uses
    # the exact shoulder weights. Smoothly introduce head influence between.
    sw = np.zeros((len(loop), 34))
    np.add.at(sw, (np.arange(len(loop))[:, None], skin[0][loop]), skin[1][loop])
    sw = np.stack(
        [
            np.interp(perimeter(bands[0]), perimeter(low), sw[:, i], period=1.0)
            for i in range(34)
        ],
        1,
    )
    middle = []
    for ring in bands:
        y = ring[:, 1:2]
        transfer = smooth(cut, 1.21, y)
        weights = sw * (1 - transfer)
        weights[:, 7] += transfer[:, 0]
        nod = smooth(1.12, 1.365, y)
        weights *= 1 - nod
        weights[:, 8] += nod[:, 0]
        middle.append(weights)
    w = np.vstack(middle)
    j = np.argsort(-w, axis=1)[:, :4]
    w = np.take_along_axis(w, j, axis=1)
    w /= w.sum(1)[:, None]
    hj, hw = rigid(len(top_v), 8)
    joints = np.vstack((skin[0], j, hj))
    weights = np.vstack((skin[1], w, hw))
    uv = cyl(
        np.arctan2(top_v[:, 0], top_v[:, 2] + 0.006),
        np.clip((2.01 - top_v[:, 1]) / 0.76, 0, 1),
    )
    crown = Surface("head", 0, top_v, top_f, allnorm[head_start:], uv, hj, hw)
    return verts, all_faces, allnorm, (joints, weights), crown


def body(d, b, lod, skull):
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
        17: (18, 0.31),
        18: (19, 0.34),
        20: (21, 0.31),
        21: (22, 0.34),
        28: (29, 0.25),
        29: (30, 0.34),
        31: (32, 0.25),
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
        [0.214, 0.344, 0.396, 0.378, 0.309, 0.264, 0.191, 0.13],
    )
    rz = np.interp(
        y,
        [0.40, 0.50, 0.64, 0.78, 0.94, 1.06, 1.17, 1.27],
        [0.156, 0.256, 0.316, 0.312, 0.252, 0.201, 0.156, 0.11],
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
    v, faces = belly_surface(v, faces)
    envelope = v.copy()
    source_faces = faces.copy()
    v, faces = fast_simplification.simplify(
        v, faces, target_count=[3500, 780, 173][lod], agg=6
    )
    if lod == 0:
        v, faces = subdivide(v, faces)
    v, faces, loop = section(v, faces, 0.9571, False)
    tree = cKDTree(source)
    dist, near = tree.query(v, k=4)
    skin = fitted_skin(j, w, near, dist)
    # Ease the outer paw away from the folded knee at the broad inherited
    # hand scale. Taper the correction through the forearm without moving a joint.
    influence = np.isin(skin[0], [19, 22]) + 0.32 * np.isin(skin[0], [18, 21])
    v[:, 0] += 0.023 * np.sign(v[:, 0]) * (influence * skin[1]).sum(1)
    palms = (np.isin(skin[0], [19, 22]) * skin[1]).sum(1)
    curl = palms * smooth(0.685, 0.53, v[:, 1])
    v[:, 2] -= 0.014 * curl
    v[:, 1] += 0.006 * curl
    v, faces, n, skin, crown = attach_throat(
        v, faces, loop, skin, skull, lod, envelope, source_faces
    )
    dom = skin[0][np.arange(len(v)), skin[1].argmax(1)]
    tags = np.where((dom >= 17) & (dom <= 22), 1, np.where(dom >= 28, 2, 0))
    use = np.array([np.sum(tags[faces] == i, 1) for i in range(3)]).argmax(0)
    # The cream breast crosses the deltoid. Keep it on the same pigment
    # chart until the upper arm reaches its solid tawny coat.
    use[(use == 1) & (v[faces, 1].max(1) > 0.84)] = 0
    out = []
    for i, name in enumerate(("body", "arm", "leg")):
        ff = faces[use == i]
        idx, local = np.unique(ff, return_inverse=True)
        q = v[idx]
        x, y, z = q.T
        if i == 0:
            cx = 0
            cz = -0.006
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
        uv = cyl(np.arctan2(x - cx, z - cz), vv if i == 0 else np.clip(vv, 0, 1))
        # Arm and foot charts carry their own longitudinal colors. At mixed
        # shoulder and hip edges use the same rest-space pigment for both charts.
        tint = body_pigment(x, y, z)
        arm = np.sum(np.isin(skin[0][idx], np.arange(17, 23)) * skin[1][idx], axis=1)
        cuff = arm * smooth(
            0.975,
            0.680,
            y + 0.024 * np.sin(3 * np.arctan2(x - np.sign(x) * 0.47, z - 0.12)),
        )
        tint += (np.array([41.0, 34.0, 35.0]) - tint) * cuff[:, None]
        tint += (np.array([40.0, 33.0, 33.0]) - tint) * smooth(0.36, 0.14, y)[:, None]
        ratio = np.clip(tint / [244.0, 239.0, 229.0], 0, 1) ** 2.2
        if i == 0:
            ratio **= (1 - torso_atlas_weight(x, y, z))[:, None]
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
    return [*out, crown]

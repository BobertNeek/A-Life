"""Fit the Sculta lantern to the existing post, reusing island materials.

The source GLB is the unmodified export of lantern/petal.sculta with
sculta-3d 0.4.6. Re-export it in millimetres after editing the recipe.
The normal island PBR bake and the game require no Sculta installation.
"""

from pathlib import Path

import numpy as np
from build_island_geology import FORMATS, Glb


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def cross(tris):
    return np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])


def bend_petals(pos):
    # Each sheet spans two of the twelve glass facets. Sink the back slightly,
    # keeping the front in relief even where the lower glass tapers.
    outward = unit(pos.reshape(6, -1, 3).mean(1)[:, [0, 2]])
    for piece, axis in zip(pos.reshape(6, -1, 3), outward):
        xz = piece[:, [0, 2]]
        x = xz @ np.array([axis[1], -axis[0]])
        depth = xz @ axis
        radius = np.interp(piece[:, 1], [17, 44], [38, 49])
        pane = radius - abs(x) * np.tan(np.pi / 12)
        relief = np.where(depth < 48, -0.8, 2.15)
        piece[:, [0, 2]] = xz + (pane + relief - depth)[:, None] * axis


def fit(name, attrs, ids):
    # Work in the source's millimetres until the final Y-up conversion.
    p = np.round(attrs["POSITION"].astype(float) * 1000, 5)
    if name == "petals":
        bend_petals(p)
    elif name == "dew":
        # Let each diamond overlap its petal and stand clear of its front.
        xz = p[:, [0, 2]]
        outside = np.linalg.norm(xz, axis=1) > 50
        p[outside, 0] *= 52.6 / 51.4
        p[outside, 2] *= 52.6 / 51.4
    elif name == "eaves":
        p[:, [0, 2]] *= 63.35 / 63
    # Lock the original foot, both glass rims and top of the hanging loop.
    y = p[:, 1].copy()
    levels = [0, 17, 138, 213]
    heights = [0.730, 0.775, 1.155, 1.380]
    scale = 0.163 / 63.35
    p[:, [0, 2]] *= scale
    p[:, 0] += 0.18
    p[:, 1] = np.interp(y, levels, heights)
    normals = attrs["NORMAL"].astype(float)
    if name in ("petals", "dew"):
        normals.fill(0)
        np.add.at(normals, ids.ravel(), np.repeat(cross(p[ids]), 3, axis=0))
    else:
        dy = np.diff(heights) / np.diff(levels)
        normals[:, 1] *= scale / dy[np.searchsorted(levels[1:-1], y)]
    return p, unit(normals)


def unwrap(angle):
    # Triangles straddling the meridian require duplicate seam vertices.
    u = (angle / (2 * np.pi)) % 1.0
    u[np.isclose(u, 1.0)] = 0.0
    return u + ((np.ptp(u, axis=1)[:, None] > 0.5) & (u < 0.5))


def mapping(name, p, ids):
    tri = p[ids]
    x, y, z = tri.transpose(2, 0, 1)
    x = x - 0.18
    if name == "loop":
        # The original hoop runs three repeats around the loop and one
        # across its wire. Recover its circular section before projection.
        x = x * 63.35 / 0.163
        y = (y - 1.155) * 75 / 0.225 - 56
        u = unwrap(np.arctan2(y, x))
        v = unwrap(np.arctan2(z * 63.35 / 0.163, np.hypot(x, y) - 16))
        return np.stack([3 * u, v], axis=2)
    if name in ("glass", "foot", "crown", "finial", "collar", "eaves"):
        # Match build_island_props.shell and the sanctuary's planar end caps.
        u = unwrap(np.arctan2(-z, x))
        rings, row = np.unique(y, return_inverse=True)
        uv = np.stack([u, 1.0 - row.reshape(y.shape) / (len(rings) - 1)], axis=2)
        caps = np.ptp(y, axis=1) < 1e-7
        uv[caps] = tri[caps][:, :, [0, 2]] * [0.7, -0.7]
        return uv
    # Planar charts for small facets, without collapsed UVs on thin edges.
    axis = np.argmax(abs(cross(tri)), axis=1)
    uv = np.empty((*ids.shape, 2))
    for i, pair in enumerate(([2, 1], [0, 2], [0, 1])):
        uv[axis == i] = tri[axis == i][:, :, pair] * [1.0 / 2.4, -1.0 / 2.4]
    return uv


def colors(reference, p, normals, material):
    # Transfer the baked occlusion and glass tint from the original surface.
    # Keep the two trim finishes distinguishable within the single Iron draw.
    pos, n = reference["POSITION"], reference["NORMAL"]
    d2 = ((p[:, None] - pos) ** 2).sum(2) + 0.001 * (1.0 - normals @ n.T).clip(0)
    nearest = np.argpartition(d2, 4, axis=1)[:, :4]
    weights = 1.0 / (0.00005 + np.take_along_axis(d2, nearest, axis=1))
    rgba = (reference["COLOR_0"][nearest] * weights[:, :, None]).sum(1) / weights.sum(
        1
    )[:, None]
    if material == "burnished bronze":
        rgba[:, :3] *= [1.22, 0.82, 0.47]
    elif material == "oxidised copper":
        rgba[:, :3] *= [0.48, 0.91, 0.90]
    return np.round(rgba.clip(0, 255)).astype("u1")


def fit_lantern(model):
    """Replace only the metalwork and glass. Keep the light and mounting points."""
    source = Glb(Path(__file__).with_name("lantern") / "petal.glb")
    target = {}
    for mesh in model.doc["meshes"]:
        (pr,) = mesh["primitives"]
        name = model.doc["materials"][pr["material"]]["name"]
        if name in ("Iron", "AmberGlass"):
            target[name] = pr

    # The colour transfer expects the original eight-sided cage. Reapplying
    # it to the finished ironwork would multiply the metal tints on each bake.
    if set(target) != {"Iron", "AmberGlass"} or any(
        model.doc["accessors"][target[name]["indices"]]["count"] != triangles * 3
        for name, triangles in (("Iron", 644), ("AmberGlass", 60))
    ):
        raise ValueError(
            "Expected the original island lamp as the source for the petal fit"
        )

    def read(index):
        a = model.doc["accessors"][index]
        view = a["bufferView"]
        if view in model.replace:
            return np.frombuffer(
                model.replace[view], FORMATS[a["componentType"]]
            ).reshape(a["count"], -1)
        return model.attr(index)

    reference = {
        k: {attr: read(i) for attr, i in pr["attributes"].items()}
        for k, pr in target.items()
    }
    groups = {"Iron": [], "AmberGlass": []}
    for node in source.doc["nodes"]:
        name = node["name"]
        (pr,) = source.doc["meshes"][node["mesh"]]["primitives"]
        material = source.doc["materials"][pr["material"]]["name"]
        attrs = {k: source.attr(i) for k, i in pr["attributes"].items()}
        ids = source.attr(pr["indices"]).reshape(-1, 3)
        key = "AmberGlass" if name == "glass" else "Iron"
        p, n = fit(name, attrs, ids)
        uv = mapping(name, p, ids)
        rgba = colors(reference[key], p, n, material)
        # Split solely at texture seams, keeping the source's hard edges.
        corners = np.column_stack([ids.ravel(), uv.reshape(-1, 2).astype("<f4")])
        rows, inverse = np.unique(corners, axis=0, return_inverse=True)
        idx = rows[:, 0].astype(int)
        data = [p[idx], n[idx], rows[:, 1:], rgba[idx]]
        groups[key].append((data, inverse.reshape(-1, 3)))

    for name, pr in target.items():
        data, indices = zip(*groups[name])
        offsets = np.cumsum([0] + [len(a[0]) for a in data[:-1]])
        faces = np.vstack([f + off for f, off in zip(indices, offsets)])
        assert faces.max() < 65535
        streams = [np.vstack(a) for a in zip(*data)] + [faces.reshape(-1, 1)]
        accessors = [
            pr["attributes"][k] for k in ("POSITION", "NORMAL", "TEXCOORD_0", "COLOR_0")
        ]
        for i, values in zip(accessors + [pr["indices"]], streams):
            a = model.doc["accessors"][i]
            arr = values.astype(FORMATS[a["componentType"]])
            a["count"] = len(arr)
            if "min" in a:
                a.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
            model.replace[a["bufferView"]] = arr.tobytes()

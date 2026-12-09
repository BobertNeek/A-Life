"""Bake ambient visibility into existing colour streams, shared across LODs.

Opaque surfaces and the alpha coverage of leaf sprays are area-sampled into an
object-space density volume. Rays through that volume catch the pavilion eaves,
root arch, post sockets and overlapping interior foliage.
"""

import numpy as np
from build_sanctuary_pack import SPECIES
from scipy import ndimage as nd


def primitive_data(g):
    for mesh in g.doc["meshes"]:
        for p in mesh["primitives"]:
            a = p["attributes"]
            yield mesh["name"], p, a, g.doc["materials"][p["material"]]


def shade(g):
    parts = list(primitive_data(g))
    high = [part for part in parts if part[0].endswith("_L0")]
    if not high:
        return
    points = np.vstack([g.attr(a["POSITION"]) for _, _, a, _ in high])
    step = max(np.ptp(points, axis=0)) / 52
    origin = points.min(0) - step * 2
    dims = tuple(np.ceil((points.max(0) - origin) / step).astype(int) + 4)
    density = np.zeros(dims, np.float32)
    for name, p, a, m in high:
        tri = g.attr(a["POSITION"])[g.attr(p["indices"]).reshape(-1, 3)]
        area = (
            np.linalg.norm(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
            )
            * 0.5
            / step**2
        )
        alpha = None
        if m.get("alphaMode") == "MASK":
            im = g.image(
                m["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            ).convert("RGBA")
            alpha = np.asarray(im)[:, :, 3]
            coords = g.attr(a["TEXCOORD_0"])[g.attr(p["indices"]).reshape(-1, 3)]
        count = 4 ** np.ceil(np.log(np.maximum(1, area * 2)) / np.log(4)).astype(
            int
        ).clip(0, 5)
        for n in np.unique(count):
            sel = count == n
            # Uniform low-discrepancy sample sequence over each triangle.
            r = np.sqrt((np.arange(n) + 0.5) / n)
            u = (np.arange(n) * 0.61803398875 + 0.5) % 1
            bary = np.stack((1 - r, r * (1 - u), r * u), axis=1)
            pts = (bary @ tri[sel] - origin) / step
            coverage = 1
            if alpha is not None:
                tex = (bary @ coords[sel]) % 1
                coverage = (
                    alpha[
                        (tex[:, :, 1] * len(alpha)).astype(int),
                        (tex[:, :, 0] * alpha.shape[1]).astype(int),
                    ]
                    > 100
                ) * 0.69
            weight = np.broadcast_to(area[sel, None] * coverage / n, pts.shape[:2])
            ij = np.floor(pts).astype(int)
            np.add.at(density, tuple(ij.transpose(2, 0, 1)), weight)
    density = nd.gaussian_filter(np.minimum(density, 2.5), 0.62, mode="constant")
    # A single shared sky-visibility field avoids divergent colour on co-located
    # leaves, bark seams and vertices belonging to different distance models.
    grid = np.indices(dims, dtype=np.float32)
    visibility = np.zeros(dims, np.float32)
    for k in range(15):
        elev = (k + 0.55) / 15
        angle = k * 2.39996323
        axis = np.array(
            [
                np.cos(angle) * np.sqrt(1 - elev**2),
                elev,
                np.sin(angle) * np.sqrt(1 - elev**2),
            ]
        )
        optical = np.zeros(dims, np.float32)
        for dist, length in (
            (1.5, 1),
            (2.8, 1.5),
            (4.8, 2.3),
            (7.7, 3.1),
            (12, 5),
            (18, 7),
            (27, 10),
        ):
            optical += (
                nd.map_coordinates(
                    density,
                    grid + axis[:, None, None, None] * dist,
                    order=1,
                    mode="constant",
                )
                * length
            )
        visibility += np.exp(-1.05 * optical) / 15
    for name, p, a, m in parts:
        if "COLOR_0" not in a:
            continue
        key = m["name"]
        pos = g.attr(a["POSITION"])
        normal = g.attr(a["NORMAL"])
        offset = 0.35 if key in SPECIES else 0.72
        vis = nd.map_coordinates(
            visibility,
            ((pos - origin) / step + normal * offset).T,
            order=1,
            mode="nearest",
        ).clip(0, 1)
        leaf = key in SPECIES
        if leaf:
            shade = (
                np.array([0.43, 0.56, 0.55]) * (1 - vis[:, None])
                + np.array([1.12, 1.035, 0.87]) * vis[:, None]
            )
        else:
            # Preserve diffuse bounce in deep shelter; emission is independent.
            shade = (0.60 + 0.40 * vis[:, None]) * np.array([1, 0.995, 0.982])
        color = g.attr(a["COLOR_0"])
        g.set_stream(a["COLOR_0"], color * shade, True)

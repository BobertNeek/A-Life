"""Write seam-locked glTF LODs and verify the exported terrain against HLAND001."""

import json
import struct
from types import SimpleNamespace

import numpy as np
from build_island_geology import Glb
from build_island_v2 import FIELD, OUT, ROOT, STEP, ZONES, N, smooth
from finished_island_glb import save
from island_geology_lod import chunk, leaves
from island_ground_finish import png
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


def paths(h, water):
    # Each node represents a whole 2.8125 m cell. Test both authoritative
    # triangle gradients and the maximum water depth at their four vertices.
    a, b, c, d = h[:-1, :-1], h[:-1, 1:], h[1:, 1:], h[1:, :-1]
    grade = np.maximum(np.hypot(b - a, c - b), np.hypot(c - d, d - a)) / STEP
    dep = water - h
    wet = np.maximum.reduce([dep[:-1, :-1], dep[:-1, 1:], dep[1:, 1:], dep[1:, :-1]])
    ok = (grade <= np.tan(np.deg2rad(28))) & (wet <= 0.55)
    ids = np.arange(ok.size).reshape(ok.shape)
    links = []
    costs = []
    cost = 1 + 5 * grade**1.5 + 1.5 * np.maximum(wet, 0)
    for dr, dc in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        rr, cc = np.nonzero(ok)
        nr, nc = rr + dr, cc + dc
        v = (nr < ok.shape[0]) & (nc >= 0) & (nc < ok.shape[1])
        rr, cc, nr, nc = (i[v] for i in (rr, cc, nr, nc))
        v = ok[nr, nc] & ok[nr, cc] & ok[rr, nc]
        links.append((ids[rr[v], cc[v]], ids[nr[v], nc[v]]))
        costs.append(np.hypot(dr, dc) * (cost[rr[v], cc[v]] + cost[nr[v], nc[v]]) / 2)
    graph = coo_matrix(
        (np.concatenate(costs), np.concatenate(links, axis=1)), shape=(ok.size, ok.size)
    ).tocsr()
    points = {}
    valid = np.column_stack(np.nonzero(ok))
    for name, (x, z) in ZONES.items():
        ij = np.array([(z + 450) / STEP - 0.5, (x + 450) / STEP - 0.5])
        nearest = valid[np.argmin(np.sum((valid - ij) ** 2, axis=1))]
        assert np.linalg.norm(nearest - ij) * STEP < 10, (name, nearest)
        points[name] = ids[tuple(nearest)]
    cost_to, pred = dijkstra(
        graph, directed=False, indices=points["nursery"], return_predecessors=True
    )
    mark = np.zeros_like(ok)
    results = {}
    for name, node in points.items():
        assert np.isfinite(cost_to[node]), f"Unreachable zone access: {name}"
        path = [node]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        r, c = np.unravel_index(path, ok.shape)
        mark[r, c] = True
        results[name] = round(float(np.rad2deg(np.arctan(grade[r, c].max()))), 2)
    # Convert centre-sampled trail distances back to vertex samples.
    distance = nd.distance_transform_edt(~mark) * STEP
    row, col = np.indices(h.shape, dtype=float) - 0.5
    return (
        nd.map_coordinates(distance, [row, col], order=1, mode="nearest"),
        results,
        ok,
    )


class Asset:
    def __init__(self):
        self.data = bytearray()
        self.doc = {
            "asset": {"version": "2.0", "generator": "A-Life island-v2 bake"},
            "bufferViews": [],
            "accessors": [],
            "nodes": [],
            "meshes": [],
            "materials": [],
            "scenes": [],
            "scene": 0,
        }

    def accessor(self, array, index=False, bounds=False):
        arr = np.ascontiguousarray(
            array,
            dtype="<u2"
            if index and np.max(array) < 65536
            else "<u4"
            if index
            else "<f4",
        )
        self.data.extend(bytes(-len(self.data) % 4))
        self.doc["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": len(self.data),
                "byteLength": arr.nbytes,
                "target": 34963 if index else 34962,
            }
        )
        self.data.extend(arr.tobytes())
        a = {
            "bufferView": len(self.doc["bufferViews"]) - 1,
            "count": len(arr),
            "type": "SCALAR" if index else f"VEC{arr.shape[1]}",
            "componentType": 5123
            if index and arr.itemsize == 2
            else 5125
            if index
            else 5126,
        }
        if bounds:
            a.update(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())
        self.doc["accessors"].append(a)
        return len(self.doc["accessors"]) - 1

    def mesh(self, name, attributes, faces, material):
        attrs = {
            k: self.accessor(v, bounds=k == "POSITION") for k, v in attributes.items()
        }
        prim = {
            "attributes": attrs,
            "indices": self.accessor(faces.ravel(), index=True),
            "material": material,
        }
        self.doc["nodes"].append({"name": name, "mesh": len(self.doc["meshes"])})
        self.doc["meshes"].append({"name": name, "primitives": [prim]})

    def write(self, path, scenes):
        self.doc.update(buffers=[{"byteLength": len(self.data)}], scenes=scenes)
        save(self.doc, self.data, path)


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def mix_colors(a, b, factor):
    return a + (np.asarray(b) - a) * factor


def water_mesh(x, z, h, w):
    # Clip triangles at their intersection with the authority triangles. A
    # shoreline vertex lies on the bed even where two local stages meet.
    wet = (w > 0) & (h < w)
    nearest = nd.distance_transform_edt(
        ~wet, return_distances=False, return_indices=True
    )
    stage = np.where(wet, w, np.where(w > 0, w, w[tuple(nearest)]))
    stage = np.where(wet, stage, np.minimum(stage, h - 0.015))
    depth = stage - h
    surface = np.stack((x, stage, z, depth), axis=-1).reshape(-1, 4)
    ids = np.arange(h.size).reshape(h.shape)
    mask = wet[:-1, :-1] | wet[:-1, 1:] | wet[1:, 1:] | wet[1:, :-1]
    rows, cols = np.nonzero(mask)
    vertices, faces, lookup = [], [], {}

    def vertex(key, point):
        if key not in lookup:
            lookup[key] = len(vertices)
            vertices.append(point)
        return lookup[key]

    for r, c in zip(rows, cols):
        a, b, e, d = ids[r, c], ids[r, c + 1], ids[r + 1, c + 1], ids[r + 1, c]
        for tri in [(a, e, b), (a, d, e)]:
            ring = []
            for i, j in zip(tri, (tri[1], tri[2], tri[0])):
                v, u = surface[i], surface[j]
                if v[3] > 0:
                    ring.append(vertex((i, i), v))
                if (v[3] > 0) != (u[3] > 0):
                    point = v + v[3] / (v[3] - u[3]) * (u - v)
                    ring.append(vertex((min(i, j), max(i, j)), point))
            for k in range(1, len(ring) - 1):
                faces.append((ring[0], ring[k], ring[k + 1]))
    v = np.array(vertices)
    px, _, pz, dep = v.T
    t = smooth(0.04, 4.4, dep)[:, None]
    rgb = (1 - t) * np.array([116, 178, 147]) + t * np.array([16, 103, 103])
    # Broad underwater colour variation is aperiodic. The lake has one
    # opaque surface. Depth and mineral variations share its geometry.
    from build_island_v2 import noise

    eddy = noise(px, pz, 9, 710) + 0.36 * noise(px, pz, 3.5, 831)
    rgb += eddy[:, None] * np.asarray([11, 16, 13])
    thermal = (px > 85) & (px < 206) & (pz < -151) & (pz > -257)
    mineral = smooth(0.05, 1.6, dep)[:, None]
    rgb[thermal] = (
        (1 - mineral) * [159, 222, 187]
        + mineral * [12, 147, 153]
        + eddy[:, None] * [5, 10, 8]
    )[thermal]
    runs = (pz < -90) & (pz > -254) & (np.abs(px) < 64)
    headwater = runs * smooth(198, 231, -pz)
    rgb = mix_colors(rgb, [43, 94, 88], (0.72 * headwater)[:, None])
    turbulence = np.maximum.reduce(
        [np.exp(-(((pz + k) / 5.6) ** 2)) for k in (113, 148, 187)]
    )
    tails = np.maximum.reduce(
        [np.exp(-(((pz + k) / 4.8) ** 2)) for k in (106, 140, 179)]
    )
    foam = np.clip(turbulence * 0.86 + tails * (0.46 + 0.33 * eddy), 0, 1) * runs
    rgb = mix_colors(rgb, [249, 252, 247], foam[:, None])
    # Dissolve into the bathymetric colour of the ocean at the low delta.
    rgb = mix_colors(rgb, [94, 178, 162], smooth(287, 318, pz)[:, None])
    asset = Asset()
    asset.doc["materials"] = [
        {
            "name": "Emerald freshwater",
            "doubleSided": False,
            "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.38},
        }
    ]
    face_array = np.asarray(faces)
    center = v[face_array].mean(axis=1)
    cascade = (center[:, 2] < -94) & (center[:, 2] > -215) & (abs(center[:, 0]) < 37)
    # Only the moving cascade carries a fine foam texture, stretched in
    # the direction of gravity. Calm water never samples that texture.
    rng = np.random.default_rng(850)
    s = rng.normal(size=(768, 512))
    streak = nd.gaussian_filter(s, (24, 1.8), mode="reflect")
    streak = (streak - streak.mean()) / streak.std()
    fine = nd.gaussian_filter(s, (7, 0.85), mode="reflect")
    froth = nd.gaussian_filter(rng.normal(size=s.shape), (3.5, 3), mode="reflect")
    st = np.indices(s.shape, dtype=float)
    world_z = -220 + 135 * st[0] / (s.shape[0] - 1)
    from build_island_v2 import GORGE

    axis_x, axis_z = np.asarray(GORGE).T
    st[1] -= 3.8 * np.interp(world_z, axis_z, axis_x)
    st[1] += 1.1 * froth / froth.std()
    ribbons = nd.map_coordinates(
        streak + 0.35 * fine / fine.std(), st, order=1, mode="reflect"
    )
    streak_mask = np.maximum.reduce(
        [np.exp(-(((world_z + k) / 4.4) ** 2)) for k in (113, 148, 187)]
    )
    impact_mask = np.maximum.reduce(
        [np.exp(-(((world_z + k) / 3.8) ** 2)) for k in (106, 140, 179)]
    )
    # Thin aerated fingers braid down the lips. Their directional structure
    # disappears in each impact pool, which carries scattered bubbles instead.
    shade = streak_mask * smooth(-1.6, 1.3, ribbons)
    shade += 0.44 * impact_mask * smooth(-1.1, 1.4, froth / froth.std())
    dye = np.uint8(255 - np.minimum(1, shade)[..., None] * [100, 76, 68])
    blob = png(dye)
    asset.doc["bufferViews"].append(
        {"buffer": 0, "byteOffset": 0, "byteLength": len(blob)}
    )
    asset.data.extend(blob)
    asset.doc.update(
        images=[{"bufferView": 0, "mimeType": "image/png"}], textures=[{"source": 0}]
    )
    # Sun glints on small, intersecting groups of capillary ripples.
    # A low-amplitude filtered normal keeps the lake legible at grazing angles.
    water_noise = rng.normal(size=(256, 256))
    ripples = nd.gaussian_filter(water_noise, (2.2, 6.1), mode="wrap")
    ripples += 0.54 * nd.gaussian_filter(water_noise, (4.5, 2.7), mode="wrap")
    ny, nx = [
        (np.roll(ripples, -1, axis=i) - np.roll(ripples, 1, axis=i)) for i in (0, 1)
    ]
    norm = np.stack((-nx * 3, ny * 3, np.ones_like(nx)), axis=-1)
    norm /= np.linalg.norm(norm, axis=2, keepdims=True)
    normal_blob = png(np.uint8(127.5 * (norm + 1)))
    asset.data.extend(bytes(-len(asset.data) % 4))
    asset.doc["bufferViews"].append(
        {"buffer": 0, "byteOffset": len(asset.data), "byteLength": len(normal_blob)}
    )
    asset.data.extend(normal_blob)
    asset.doc["images"].append({"bufferView": 1, "mimeType": "image/png"})
    asset.doc["textures"].append({"source": 1})
    asset.doc["materials"][0]["normalTexture"] = {"index": 1, "scale": 0.48}
    asset.doc["materials"].append(
        {
            "name": "Mist Falls aerated chutes",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0,
                "roughnessFactor": 0.52,
            },
        }
    )
    uv = np.column_stack(((px + 42) / 84, (pz + 220) / 135))
    for label, sel, mat in [("Inland_water", ~cascade, 0), ("Mist_Falls", cascade, 1)]:
        keys, idx = np.unique(face_array[sel], return_inverse=True)
        attrs = {
            "POSITION": v[keys, :3],
            "COLOR_0": linear(np.clip(rgb[keys] / 255, 0, 1)),
        }
        if mat:
            attrs["TEXCOORD_0"] = uv[keys]
        else:
            attrs["TEXCOORD_0"] = np.column_stack(
                ((px + 0.55 * pz) / 5.3, (pz - 0.55 * px) / 5.3)
            )[keys]
        asset.mesh(label, attrs, idx, mat)
    asset.write(OUT / "inland-water.glb", [{"nodes": [0, 1]}])


def export(x, z, h, water, pigment, masks):
    asset = Asset()
    names = ["pigment", "relief", "close-pigment", "close-normal", "close-roughness"]
    asset.doc.update(
        images=[{"uri": f"geology/{n}.png"} for n in names],
        textures=[{"source": i, "sampler": int(i >= 2)} for i in range(5)],
        samplers=[{"wrapS": 33071, "wrapT": 33071}, {"wrapS": 10497, "wrapT": 10497}],
    )
    for near in (False, True):
        asset.doc["materials"].append(
            {
                "name": "Contact geology" if near else "Catchment geology",
                "normalTexture": {"index": 3 if near else 1, "texCoord": int(near)},
                "pbrMetallicRoughness": {
                    "baseColorTexture": {
                        "index": 2 if near else 0,
                        "texCoord": int(near),
                    },
                    "metallicFactor": 0,
                    "roughnessFactor": 1,
                    "metallicRoughnessTexture": {"index": 4, "texCoord": 1},
                },
            }
        )
    m = np.asarray(Image.open(OUT / "geology/close-pigment.png")) / 255
    close_mean = linear(m).reshape(2, 512, 2, 512, 3).mean(axis=(1, 3)).reshape(4, 3)
    dz, dx = np.gradient(h, STEP)
    normal = np.stack((-dx, np.ones_like(h), -dz), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    swatch = np.zeros(h.shape, int)
    swatch[(np.hypot(dx, dz) > 0.45) | (h > 91)] = 1
    swatch[(water > h) | (masks["gorge"] < 8) | (masks["thermal"] > -5)] = 2
    swatch[(abs(z - 220) < 6) & (masks["river"] < 16)] = 2
    swatch[(z > 253) & (masks["inland"] < 28) & (np.hypot(dx, dz) < 0.40)] = 3
    scenes = []
    for lod, (step, coast, land) in enumerate(
        [(1, 0, 0), (4, 0.17, 0.55), (16, 0.68, 2.18)]
    ):
        if step == 1:
            geom = ({(i, j): 1 for j in range(N - 1) for i in range(N - 1)}, set())
            geom[1].update((i, j) for j in range(N) for i in range(N))
        else:
            geom = leaves(SimpleNamespace(h=h), step, coast, land)
        # Give every LOD the same complete edge polyline on every shared
        # chunk boundary. Mixed neighbours meet without a skirt or depth bias.
        geom[1].update(
            (i, j) for j in range(N) for i in range(N) if i % 32 == 0 or j % 32 == 0
        )
        nodes = []
        for row in range(0, N - 1, 32):
            for col in range(0, N - 1, 32):
                keys, indices = chunk(col, row, geom)
                faces = indices.reshape(-1, 3)
                i, j, skirt = np.asarray(keys).T
                faces = faces[~np.any(skirt[faces], axis=1)]
                selected, indices = np.unique(faces, return_inverse=True)
                i, j = i[selected], j[selected]
                pos = np.column_stack((x[j, i], h[j, i], z[j, i]))
                uv = (pos[:, [0, 2]] + 450) / 900
                attrs = {
                    "POSITION": pos,
                    "NORMAL": normal[j, i],
                    "TEXCOORD_0": uv,
                    "TEXCOORD_1": pos[:, [0, 2]] / 4.7,
                }
                if lod == 0:
                    # Weld by geography AND contact material. UVs reflect
                    # inside each swatch, preserving a single draw per chunk.
                    faces = indices.reshape(-1, 3)
                    # Each ground cell gets a rotated, offset crop. The two
                    # triangles share its mapping, breaking the mirrored lattice.
                    base_i = i[faces].min(axis=1)
                    base_j = j[faces].min(axis=1)
                    tile_id = base_j * N + base_i
                    split, indices = np.unique(
                        faces * (N * N) + tile_id[:, None], return_inverse=True
                    )
                    pick, tile = split // (N * N), split % (N * N)
                    tx, tz = tile % N, tile // N
                    slot = swatch[tz, tx]
                    attrs = {name: stream[pick] for name, stream in attrs.items()}
                    rng0 = (tile * 1664525 + 1013904223) % 4294967296
                    angle = (rng0 % 97) * 0.071 + ((tile * 31) % 13)
                    u0, v0 = i[pick] - tx - 0.5, j[pick] - tz - 0.5
                    dd = np.column_stack(
                        (
                            u0 * np.cos(angle) - v0 * np.sin(angle),
                            u0 * np.sin(angle) + v0 * np.cos(angle),
                        )
                    )
                    off = (
                        np.column_stack(((tile * 53) % 97, (tile * 27) % 83)) / [97, 83]
                        - 0.5
                    )
                    quadrant = np.column_stack((slot % 2, slot // 2))
                    attrs["TEXCOORD_1"] = (quadrant + 0.5 + dd * 0.55 + off * 0.18) / 2
                    uv = uv[pick]
                    u, v = np.clip(np.int32(uv * len(pigment)), 0, len(pigment) - 1).T
                    attrs["COLOR_0"] = np.minimum(
                        1, linear(pigment[v, u] / 255) / close_mean[slot]
                    )
                nodes.append(len(asset.doc["nodes"]))
                asset.mesh(
                    f"Island_{col // 32}_{row // 32}_L{lod}",
                    attrs,
                    indices,
                    int(lod == 0),
                )
        scenes.append({"name": f"LOD{lod}", "nodes": nodes})
    asset.write(OUT / "terrain-chunks.glb", scenes)
    water_mesh(x, z, h, water)


def verify_catchment(h):
    """Check the welded exported triangles across material and pool boundaries."""
    asset = Glb(OUT / "inland-water.glb")
    vertices, faces = [], []
    offset = 0
    for mesh in asset.doc["meshes"]:
        for prim in mesh["primitives"]:
            pos = asset.attr(prim["attributes"]["POSITION"])
            faces.append(
                asset.attr(prim["indices"]).astype(int).reshape(-1, 3) + offset
            )
            vertices.append(pos)
            offset += len(pos)
    pos, index = np.unique(np.vstack(vertices), axis=0, return_inverse=True)
    pools = pos[
        (pos[:, 0] > 85) & (pos[:, 0] < 206) & (pos[:, 2] < -151) & (pos[:, 2] > -257)
    ]
    levels = np.array([71.6, 76.3, 80.1])
    assert np.abs(pools[:, 1, None] - levels).min(axis=1).max() < 0.03
    tri = index.ravel()[np.vstack(faces)]
    assert len(np.unique(np.sort(tri, axis=1), axis=0)) == len(tri)
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    assert counts.max() == 2
    # Every exposed shoreline edge must meet an authoritative terrain triangle.
    rim = pos[np.unique(edges[counts == 1])].astype(float)
    i, j = ((rim[:, [0, 2]] + 450) / STEP).T
    c, r = i.astype(int), j.astype(int)
    u, v = i - c, j - r
    bed = (
        (1 - np.maximum(u, v)) * h[r, c]
        + np.minimum(u, v) * h[r + 1, c + 1]
        + np.maximum(u - v, 0) * h[r, c + 1]
        + np.maximum(v - u, 0) * h[r + 1, c]
    )
    gap = np.max(np.abs(rim[:, 1] - bed))
    assert gap < 0.0001, gap
    print("Maximum water-to-bank intersection error (m)", round(float(gap), 7))
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(pos), len(pos)))
    _, labels = connected_components(graph, directed=False)
    for network in (
        [
            (-49, -235),
            (-8, -185),
            (6, -168),
            (-7, -151),
            (-17, -113),
            (0, -40),
            (15, 130),
            (25, 220),
            (44, 310),
        ],
        [(247, 55), (244, 81), (282, 54), (297, 125)],
    ):
        components = []
        for anchor in network:
            distance = np.linalg.norm(pos[:, [0, 2]] - anchor, axis=1)
            assert distance.min() < 12, anchor
            components.append(labels[distance.argmin()])
        assert len(set(components)) == 1, (network, components)


def verify(water):
    raw = FIELD.read_bytes()
    assert struct.unpack_from("<8sIIfffI", raw) == (
        b"HLAND001",
        N,
        N,
        -450,
        -450,
        STEP,
        0,
    )
    h = np.frombuffer(raw[32:], dtype="<f4").reshape(N, N)
    verify_catchment(h)
    _, routes, walk = paths(h, water)
    from build_island_v2 import ASCENT, SWITCH, distance_line

    xx, zz = np.meshgrid(
        -450 + (np.arange(N - 1) + 0.5) * STEP, -450 + (np.arange(N - 1) + 0.5) * STEP
    )
    for line in (SWITCH, ASCENT, [(2, 215), (25, 220), (51, 226)]):
        distance, _ = distance_line(xx, zz, line)
        components, _ = nd.label(walk & (distance <= 6))
        endpoints = []
        for px, pz, *_ in (line[0], line[-1]):
            i, j = round((px + 450) / STEP - 0.5), round((pz + 450) / STEP - 0.5)
            endpoints.append(
                set(components[j - 1 : j + 2, i - 1 : i + 2].ravel()) - {0}
            )
        assert endpoints[0] & endpoints[1], f"Disconnected 6 m corridor at {line[0]}"
    glb = Glb(OUT / "terrain-chunks.glb")
    counts = [0] * 3
    errors = [[], [], []]
    for m in glb.doc["meshes"]:
        _, cx, cz, level = m["name"].split("_")
        lod = int(level[1:])
        prim = m["primitives"][0]
        pos = glb.attr(prim["attributes"]["POSITION"])
        i, j = np.rint((pos[:, [0, 2]] + 450) / STEP).astype(int).T
        assert np.array_equal(pos[:, 1], h[j, i])
        tri = glb.attr(prim["indices"]).reshape(-1, 3)
        counts[lod] += len(tri)
        # Count actual topological boundary edges and compare to full-resolution sides.
        welded = (j * N + i)[tri]
        if lod == 0:
            offsets = np.sort(welded, axis=1) - welded.min(axis=1)[:, None]
            assert np.all(
                (offsets[:, 2] == N + 1) & ((offsets[:, 1] == 1) | (offsets[:, 1] == N))
            )
        edges = np.sort(
            np.vstack((welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]])), axis=1
        )
        edges, n = np.unique(edges, axis=0, return_counts=True)
        boundary = edges[n == 1]
        assert (n <= 2).all() and len(boundary) == 128
        u, v = boundary.T
        ui, uj = u % N, u // N
        vi, vj = v % N, v // N
        assert np.all(np.abs(ui - vi) + np.abs(uj - vj) == 1)
        x0, z0 = 32 * int(cx), 32 * int(cz)
        assert np.all(
            ((ui == vi) & ((ui == x0) | (ui == x0 + 32)))
            | ((uj == vj) & ((uj == z0) | (uj == z0 + 32)))
        )
        # Rasterise simplified triangles on the authority grid and half-grid.
        # Near triangles match indices/winding of TerrainSurface::cell_triangles.
        local = np.zeros((65, 65))
        for ids in tri if lod else []:
            xx, zz = i[ids] - x0, j[ids] - z0
            yy = pos[ids, 1]
            r, c = np.mgrid[
                2 * zz.min() : 2 * zz.max() + 1, 2 * xx.min() : 2 * xx.max() + 1
            ]
            det = (xx[1] - xx[0]) * (zz[2] - zz[0]) - (xx[2] - xx[0]) * (zz[1] - zz[0])
            assert det < 0
            b = (
                (c / 2 - xx[0]) * (zz[2] - zz[0]) - (r / 2 - zz[0]) * (xx[2] - xx[0])
            ) / det
            d = (
                (xx[1] - xx[0]) * (r / 2 - zz[0]) - (zz[1] - zz[0]) * (c / 2 - xx[0])
            ) / det
            inside = (b >= -1e-8) & (d >= -1e-8) & (b + d <= 1 + 1e-8)
            local[r[inside], c[inside]] = (
                yy[0] + b * (yy[1] - yy[0]) + d * (yy[2] - yy[0])
            )[inside]
        if lod:
            r, c = np.mgrid[0:65, 0:65] / 2
            u, v = c.astype(int).clip(0, 31), r.astype(int).clip(0, 31)
            a, b = c - u, r - v
            block = h[z0 : z0 + 33, x0 : x0 + 33]
            ref = (1 - np.maximum(a, b)) * block[v, u] + np.minimum(a, b) * block[
                v + 1, u + 1
            ]
            ref += (
                np.maximum(a - b, 0) * block[v, u + 1]
                + np.maximum(b - a, 0) * block[v + 1, u]
            )
            errors[lod].extend(np.abs(ref - local).ravel())
    assert all(a <= b for a, b in zip(counts, [280000, 105000, 45000])), counts

    def face_count(filename):
        asset = Glb(OUT / filename)
        return sum(
            len(asset.attr(p["indices"])) // 3
            for m in asset.doc["meshes"]
            for p in m["primitives"]
        )

    wet_faces = face_count("inland-water.glb")
    total = np.array(counts) + wet_faces + [face_count("surface-detail.glb"), 0, 0]
    assert (total <= [280000, 105000, 45000]).all(), total
    print("Including freshwater and near cover", total.tolist())
    print(
        "Terrain triangles",
        counts,
        "; max and p95 deviation (m)",
        [
            np.round(np.percentile(e, [100, 95]), 3).tolist() if e else [0, 0]
            for e in errors
        ],
    )
    print(
        "Nursery routes: peak slope degrees",
        routes,
        "; peak elevation",
        h.max(),
        flush=True,
    )


def register():
    path = (
        ROOT
        / "crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json"
    )
    manifest = json.loads(path.read_text())
    entries = manifest["entries"]
    assets = [
        FIELD,
        OUT / "terrain-chunks.glb",
        OUT / "inland-water.glb",
        OUT / "surface-detail.glb",
        *sorted((OUT / "geology").glob("*.png")),
    ]
    for file in assets:
        asset_id = (
            "island-v2-" + file.stem if file != FIELD else "island-v2-heightfield"
        )
        data = file.read_bytes()
        digest = 0xCBF29CE484222325
        for value in data:
            digest = ((digest ^ value) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        entry = {
            "asset_id": asset_id,
            "author": "A-Life terrain art",
            "digest": f"fnv1a64:{digest:016x}",
            "external": False,
            "final_art": False,
            "generated": True,
            "generator": {
                "config_path": "scripts/build_island_v2.py",
                "date": "2026-12-08",
                "seed": "authored-island-v2",
                "tool": "island-v2 terrain bake",
            },
            "license": "A-Life-Generated-Source",
            "license_ref": "README.md",
            "local_path": file.relative_to(ROOT).as_posix(),
            "placeholder": False,
            "replacement_policy": "regenerate-from-authored-island-curves",
            "size_bytes": len(data),
            "source": "generated:island-v2-and-imagegen-material-study"
            if file.suffix == ".png"
            else "generated:island-v2",
            "usage_category": "environment-dressing",
        }
        entries[:] = [e for e in entries if e["asset_id"] != asset_id]
        entries.append(entry)
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

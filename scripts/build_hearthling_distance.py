"""Bake skinned distance meshes and a localized elder coat from the approved GLB.

Requires numpy, scipy and fast-simplification (Garland-Heckbert quadric collapse).
The source skeleton, inverse binds and animation data are copied byte-for-byte.
"""

import copy
import json
import struct
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from finished_island_glb import save

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "crates/alife_game_app/assets/creatures/hearthling"
DT = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def open_glb(path):
    b = path.read_bytes()
    size = struct.unpack_from("<I", b, 12)[0]
    return json.loads(b[20 : 20 + size]), b[28 + size :]


def attribute(doc, buf, index):
    a = doc["accessors"][index]
    v = doc["bufferViews"][a["bufferView"]]
    typ = np.dtype(DT[a["componentType"]])
    width = WIDTH[a["type"]]
    return np.ndarray(
        (a["count"], width),
        dtype=typ,
        buffer=buf,
        offset=v.get("byteOffset", 0) + a.get("byteOffset", 0),
        strides=(v.get("byteStride", width * typ.itemsize), typ.itemsize),
    ).copy()


def components(pos, faces):
    _, first, remap = np.unique(
        np.round(pos, 6), axis=0, return_index=True, return_inverse=True
    )
    verts = pos[first].astype(float)
    tri = remap[faces]
    edges = tri[:, [0, 1, 2]].ravel()
    ends = tri[:, [1, 2, 0]].ravel()
    graph = coo_matrix(
        (np.ones(len(edges)), (edges, ends)), shape=(len(verts), len(verts))
    )
    _, labels = connected_components(graph, directed=False)
    for group in np.unique(labels):
        f = tri[labels[tri[:, 0]] == group]
        idx, local = np.unique(f, return_inverse=True)
        yield (
            verts[idx],
            local.reshape(-1, 3).astype(np.int32),
            np.flatnonzero(labels[remap] == group),
        )


def silver(pos, color):
    """Feather the transition on the face; exclude the tail and back of the skull."""
    x, y, z = pos.T
    muzzle = np.exp(
        -((x / 0.225) ** 2 + ((y - 1.438) / 0.116) ** 2 + ((z - 0.408) / 0.137) ** 2)
    )
    brow = np.exp(
        -(
            ((abs(x) - 0.215) / 0.138) ** 2
            + ((y - 1.776) / 0.087) ** 2
            + ((z - 0.268) / 0.127) ** 2
        )
    )
    tip = (
        np.clip((abs(x) - 0.535) * 5.5, 0, 1)
        * np.clip((y - 1.76) * 4.4, 0, 1)
        * np.clip((0.26 - abs(z)) / 0.1, 0, 1)
    )
    flank = np.clip(
        1 + 0.075 * np.sin(87 * y + 143 * x) * np.cos(77 * z - 14 * x), 0.86, 1.13
    )
    mask = np.clip((muzzle * 0.85 + brow * 0.88 + tip * 0.92) * flank, 0, 0.94)[:, None]
    # Keep the original brush shading under the silver guard hairs.
    bright = np.clip(0.53 + 0.48 * color.max(axis=1, keepdims=True), 0.54, 0.94)
    return color * (1 - mask) + np.array([0.96, 0.90, 0.81]) * bright * mask


def pack_views(doc, buf, replacements, new_blobs=()):
    packed = bytearray()
    for i, v in enumerate(doc["bufferViews"]):
        off = v.get("byteOffset", 0)
        payload = replacements.get(i, buf[off : off + v["byteLength"]])
        packed.extend(bytes(-len(packed) % 4))
        v["byteOffset"] = len(packed)
        v["byteLength"] = len(payload)
        packed.extend(payload)
    for blob in new_blobs:
        packed.extend(bytes(-len(packed) % 4))
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(packed), byteLength=len(blob))
        )
        packed.extend(blob)
    doc["buffers"][0]["byteLength"] = len(packed)
    return packed


def adult_to_elder(doc, buf):
    d = copy.deepcopy(doc)
    p = d["meshes"][0]["primitives"][0]
    pos = attribute(d, buf, p["attributes"]["POSITION"])
    idx = p["attributes"]["COLOR_0"]
    color = attribute(d, buf, idx)
    color[:, :3] = np.rint(silver(pos, color[:, :3] / 65535) * 65535).astype("uint16")
    d["materials"][0]["name"] = "Hearthling | elder silver guard hairs"
    raw = pack_views(d, buf, {d["accessors"][idx]["bufferView"]: color.tobytes()})
    save(d, raw, HERE / "hearthling_elder.glb")


def allowance(mat, v, lod):
    x, y, _ = v.mean(0)
    if mat == 0:
        if abs(x) > 0.65 and y < 1.6:
            return (180, 54)[lod - 1]
        if abs(x) > 0.4:
            return (116, 40)[lod - 1]
        return ((680, 180) if y < 1 else (450, 128))[lod - 1]
    return [(0, 0), (106, 36), (30, 9), (12, 8), (78, 31), (18, 5)][mat][lod - 1]


def srgb(rgb):
    return np.uint8(
        np.rint(
            255
            * np.clip(
                np.where(
                    rgb < 0.0031308,
                    rgb * 12.92,
                    1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - 0.055,
                ),
                0,
                1,
            )
        )
    )


def distance(doc, buf, lod):
    import fast_simplification
    import io
    from PIL import Image

    d = copy.deepcopy(doc)
    replacements = {}
    # Each triangle owns a padded patch in a shared coat atlas; this preserves the
    # original eye surrounds and banded tail at a much lower vertex count.
    cell = 20
    grid = 46 if lod == 1 else 25
    adult = np.zeros((cell * grid, cell * grid, 3), np.uint8)
    elder = np.zeros_like(adult)
    row, col = np.mgrid[:cell, :cell]
    s = np.clip((col - 2) / (cell - 5), 0, 1)
    t = np.clip((row - 2) / (cell - 5), 0, 1)
    outside = np.maximum(s + t - 1, 0) * 0.5
    bc = np.stack((1 - s - t + 2 * outside, s - outside, t - outside), axis=-1).reshape(
        -1, 3
    )
    facecount = 0
    mats = d["materials"]
    for p in d["meshes"][0]["primitives"]:
        att = p["attributes"]
        mat = p["material"]
        original = {k: attribute(doc, buf, i) for k, i in att.items()}
        pos = original["POSITION"]
        source = original["COLOR_0"][:, :3] / 65535
        tri = attribute(doc, buf, p["indices"]).reshape(-1, 3)
        output = {k: [] for k in original}
        for v, f, ids in components(pos, tri):
            if len(f) < 8 or np.ptp(v, axis=0).max() < 0.001:
                continue
            budget = allowance(mat, v, lod)
            verts, faces = fast_simplification.simplify(
                v, f, target_count=min(budget, len(f)), agg=7
            )
            if not len(faces):
                continue
            # Global queries can bleed pupil/face or hand/hip colours at overlaps.
            tree = cKDTree(pos[ids])
            # Quadric collapse may extend small paws, eyelids or a pointed ear
            # outside the source. Pull those vertices back towards the sculpt.
            gap, nearest = tree.query(verts)
            move = np.maximum(0, 1 - 0.006 / np.maximum(gap, 1e-9))
            verts += (pos[ids[nearest]] - verts) * move[:, None] * 0.72
            # Folding a very thin lid or tuft can leave coincident front and
            # back triangles. Retain one side and prefer the source orientation.
            _, first, counts = np.unique(
                np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
            )
            faces = faces[first]
            duplicated = counts > 1
            dist, nearest = tree.query(verts, k=6)
            weights = 1 / np.maximum(dist, 0.001) ** 2
            painted = (original["NORMAL"][ids[nearest]] * weights[:, :, None]).sum(1)
            painted /= np.maximum(np.linalg.norm(painted, axis=1, keepdims=True), 1e-12)
            geo = np.cross(
                verts[faces[:, 1]] - verts[faces[:, 0]],
                verts[faces[:, 2]] - verts[faces[:, 0]],
            )
            inward = duplicated & ((geo * painted[faces].mean(axis=1)).sum(axis=1) < 0)
            faces[inward] = faces[inward][:, [0, 2, 1]]
            geo[inward] *= -1
            pts = verts[faces].reshape(-1, 3)
            smooth = np.zeros_like(verts)
            for j in range(3):
                np.add.at(smooth, faces[:, j], geo)
            smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-12)
            blend = np.clip((painted * smooth).sum(1), 0, 0.8)[:, None]
            normals = painted * blend + smooth * (1 - blend)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            invalid = np.linalg.norm(normals, axis=1) < 0.999
            normals[invalid] = original["NORMAL"][ids[nearest[invalid, 0]]]
            assert np.allclose(np.linalg.norm(normals[faces], axis=2), 1, atol=0.0002)
            output["NORMAL"].extend(normals[faces].reshape(-1, 3))
            for key in ("JOINTS_0", "WEIGHTS_0"):
                output[key].extend(
                    original[key][ids[nearest[:, 0]]][faces].reshape(-1, 4)
                )
            output["POSITION"].extend(pts)
            for triangle in verts[faces]:
                yy, xx = divmod(facecount, grid)
                assert yy < grid
                coord = np.array([[2.5, 2.5], [cell - 2.5, 2.5], [2.5, cell - 2.5]])
                output["TEXCOORD_0"].extend(
                    (coord + [xx * cell, yy * cell]) / (cell * grid)
                )
                sample = bc @ triangle
                dist, ix = tree.query(sample, k=4)
                weight = 1 / np.maximum(0.00001, dist) ** 2
                rgb = (source[ids[ix]] * weight[:, :, None]).sum(1) / weight.sum(1)[
                    :, None
                ]
                patch = np.s_[
                    yy * cell : (yy + 1) * cell, xx * cell : (xx + 1) * cell, :
                ]
                adult[patch] = srgb(rgb).reshape(cell, cell, 3)
                elder[patch] = srgb(silver(sample, rgb) if mat == 0 else rgb).reshape(
                    cell, cell, 3
                )
                facecount += 1
        n = len(output["POSITION"])
        output["COLOR_0"] = np.full((n, 4), 65535, np.uint16)

        def replace(i, data):
            a = d["accessors"][i]
            ar = np.ascontiguousarray(data, dtype=DT[a["componentType"]])
            a["count"] = len(ar)
            if "min" in a or "max" in a:
                a["min"] = ar.min(0, keepdims=True).ravel().tolist()
                a["max"] = ar.max(0, keepdims=True).ravel().tolist()
            replacements[a["bufferView"]] = ar.tobytes()

        for key, i in att.items():
            replace(i, output[key])
        replace(p["indices"], np.arange(n))
    bounds = (1200, 2000) if lod == 1 else (350, 600)
    assert bounds[0] <= facecount <= bounds[1], facecount
    d.setdefault("extensionsUsed", []).append("KHR_materials_variants")
    d.setdefault("extensions", {})["KHR_materials_variants"] = {
        "variants": [{"name": "Elder"}]
    }
    blobs = []
    # Replace the full-res normal tile with the baked coat; distance materials use geometric normals.
    for idx, image in enumerate((adult, elder)):
        file = io.BytesIO()
        Image.fromarray(image).save(file, format="PNG", optimize=True)
        if idx == 0:
            iv = d["images"][0]["bufferView"]
            replacements[iv] = file.getvalue()
            d["images"][0]["name"] = "Adult painted coat"
        else:
            iv = len(d["bufferViews"])
            d["images"].append(
                dict(name="Elder silvered coat", bufferView=iv, mimeType="image/png")
            )
            blobs.append(file.getvalue())
    # Unrelated triangles occupy adjacent atlas cells. A mip chain would mix
    # those colours at exactly the distances this mesh is intended to serve.
    d["samplers"] = [dict(minFilter=9729, magFilter=9729, wrapS=33071, wrapT=33071)]
    d["textures"] = [dict(source=0, sampler=0), dict(source=1, sampler=0)]
    for mat in mats:
        mat.pop("normalTexture", None)
        mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    old = len(mats)
    for mat in copy.deepcopy(mats):
        mat["name"] += " · elder"
        mat["pbrMetallicRoughness"]["baseColorTexture"]["index"] = 1
        mats.append(mat)
    for p in d["meshes"][0]["primitives"]:
        p.setdefault("extensions", {})["KHR_materials_variants"] = {
            "mappings": [{"material": p["material"] + old, "variants": [0]}]
        }
    raw = pack_views(d, buf, replacements, blobs)
    save(d, raw, HERE / f"hearthling_lod{lod}.glb")
    print("LOD", lod, facecount, flush=True)


if __name__ == "__main__":
    doc, binary = open_glb(HERE / "hearthling.glb")
    adult_to_elder(doc, binary)
    for level in (1, 2):
        distance(doc, binary, level)

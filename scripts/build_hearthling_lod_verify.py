"""Check the shipping skins and projected silhouettes at representative clip samples."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from build_hearthling_distance import HERE, attribute, open_glb
from build_hearthling_groom import uv_for
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp


def pose(doc, buf, action, t):
    nodes = [n.copy() for n in doc["nodes"]]
    if action:
        for chan in action["channels"]:
            s = action["samplers"][chan["sampler"]]
            times = attribute(doc, buf, s["input"]).ravel()
            values = attribute(doc, buf, s["output"])
            j = max(0, np.searchsorted(times, t, side="right") - 1)
            k = min(j + 1, len(times) - 1)
            prop = chan["target"]["path"]
            value = values[j]
            if s["interpolation"] == "LINEAR" and k != j and t > times[j]:
                if prop == "rotation":
                    value = Slerp(times[[j, k]], Rotation.from_quat(values[[j, k]]))(
                        [t]
                    ).as_quat()[0]
                else:
                    u = (t - times[j]) / (times[k] - times[j])
                    value = (1 - u) * values[j] + u * values[k]
            nodes[chan["target"]["node"]][prop] = value
    transforms = {}

    def walk(i, parent):
        n = nodes[i]
        mat = np.eye(4)
        mat[:3, :3] = Rotation.from_quat(
            n.get("rotation", [0, 0, 0, 1])
        ).as_matrix() @ np.diag(n.get("scale", [1, 1, 1]))
        mat[:3, 3] = n.get("translation", [0, 0, 0])
        transforms[i] = parent @ mat
        for child in n.get("children", []):
            walk(child, transforms[i])

    for node in doc["scenes"][0]["nodes"]:
        walk(node, np.eye(4))
    skin = doc["skins"][0]
    ibm = (
        attribute(doc, buf, skin["inverseBindMatrices"])
        .reshape(-1, 4, 4)
        .transpose(0, 2, 1)
    )
    bones = np.array([transforms[i] for i in skin["joints"]]) @ ibm
    verts = []
    faces = []
    cutouts = []
    offset = 0
    for p in doc["meshes"][0]["primitives"]:
        at = p["attributes"]
        v = attribute(doc, buf, at["POSITION"])
        j = attribute(doc, buf, at["JOINTS_0"])
        w = attribute(doc, buf, at["WEIGHTS_0"])
        assert (j < len(bones)).all() and np.allclose(w.sum(1), 1, atol=0.0002)
        skinned = np.einsum("nijk,nk,ni->nj", bones[j], np.c_[v, np.ones(len(v))], w)
        assert np.isfinite(skinned).all()
        verts.append(skinned[:, :3])
        local_faces = attribute(doc, buf, p["indices"]).reshape(-1, 3)
        mat = doc["materials"][p["material"]]
        if mat.get("alphaMode") == "MASK":
            image = doc["images"][
                doc["textures"][
                    mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                ]["source"]
            ]
            alpha = np.asarray(Image.open(HERE / image["uri"]).getchannel("A"))
            cutouts.append(
                (
                    local_faces + offset,
                    attribute(doc, buf, at["TEXCOORD_0"])[local_faces],
                    alpha,
                    mat["alphaCutoff"],
                )
            )
        else:
            faces.append(local_faces + offset)
        offset += len(v)
    return np.concatenate(verts), np.concatenate(faces), cutouts


def silhouette(v, faces, cutouts, angle):
    x = v[:, 0] * np.cos(angle) + v[:, 2] * np.sin(angle)
    y = v[:, 1] - 0.12 * (-v[:, 0] * np.sin(angle) + v[:, 2] * np.cos(angle))
    screen = np.c_[150 + x * 77, 227 - y * 77]
    xy = np.rint(screen).astype(int)
    im = Image.new("1", (320, 270))
    draw = ImageDraw.Draw(im)
    for t in xy[faces].reshape(-1, 6).tolist():
        draw.polygon(t, fill=1)
    mask = np.asarray(im).copy()
    # Transparent space between hairs is background. Rasterize cutouts in
    # screen space and interpolate UV at pixel centers through each triangle.
    for indices, coords, alpha, cutoff in cutouts:
        for tri, uv in zip(screen[indices], coords):
            lo = np.maximum(np.floor(tri.min(0)).astype(int), 0)
            hi = np.minimum(np.ceil(tri.max(0)).astype(int), [319, 269])
            if np.any(lo > hi):
                continue
            yy, xx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
            a, b = tri[1:] - tri[0]
            delta = a[0] * b[1] - a[1] * b[0]
            if abs(delta) < 1.0e-8:
                continue
            px, py = xx + 0.5 - tri[0, 0], yy + 0.5 - tri[0, 1]
            s, t = (px * b[1] - py * b[0]) / delta, (a[0] * py - a[1] * px) / delta
            inside = (s >= 0) & (t >= 0) & (s + t <= 1)
            tc = (
                uv[0]
                + s[inside, None] * (uv[1] - uv[0])
                + t[inside, None] * (uv[2] - uv[0])
            ) % 1
            lit = (
                alpha[
                    (tc[:, 1] * alpha.shape[0]).astype(int),
                    (tc[:, 0] * alpha.shape[1]).astype(int),
                ]
                >= 255 * cutoff
            )
            mask[yy[inside][lit], xx[inside][lit]] = True
    return mask


def verify_throat(doc, buf):
    """Each outward ray through the ruff should exit one layer of coat."""
    primitive = next(
        p
        for p in doc["meshes"][0]["primitives"]
        if doc["materials"][p["material"]]["name"] == "Hearthling | vertex-colored coat"
    )
    points = attribute(doc, buf, primitive["attributes"]["POSITION"]).astype(np.float64)
    triangles = points[attribute(doc, buf, primitive["indices"]).reshape(-1, 3)]
    angles = (np.arange(128) + 0.397) * 2 * np.pi / 128
    ray = np.stack((np.sin(angles), np.cos(angles)), 1)[:, None, :]

    def det(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    for y in np.linspace(1.19, 1.396, 33):
        crossing = triangles[
            (triangles[:, :, 1].min(1) < y) & (triangles[:, :, 1].max(1) > y)
        ]
        a = crossing
        b = np.roll(crossing, -1, axis=1)
        e = (a[:, :, 1] > y) != (b[:, :, 1] > y)
        a, b = a[e], b[e]
        t = (y - a[:, 1]) / (b[:, 1] - a[:, 1])
        ends = (a + (b - a) * t[:, None])[:, [0, 2]].reshape(-1, 2, 2)
        p = ends[:, 0]
        edge = ends[:, 1] - p
        with np.errstate(divide="ignore", invalid="ignore"):
            den = det(ray, edge)
            r = det(p, edge) / den
            fraction = det(p, ray) / den
        hits = ((fraction >= 0) & (fraction < 1) & (r > 0.02) & (r < 0.55)).sum(1)
        assert np.all(hits == 1), (
            "folded or open throat",
            y,
            np.unique(hits, return_counts=True),
        )


def profile_measurements(doc, buf):
    """Measure the shipping coat halfway between the eye plane and muzzle tip."""
    from build_hearthling_sculpt import EYE_RADIUS, EYE_Z

    primitive = doc["meshes"][0]["primitives"][0]
    v = attribute(doc, buf, primitive["attributes"]["POSITION"]).astype(float)
    tri = v[attribute(doc, buf, primitive["indices"]).reshape(-1, 3)]

    def intersections(a, b, axis, value):
        hit = (a[..., axis] < value) != (b[..., axis] < value)
        a, b = a[hit], b[hit]
        t = (value - a[:, axis]) / (b[:, axis] - a[:, axis])
        return a + t[:, None] * (b - a)

    # Offset one millimetre from a row of sagittal vertices to avoid measuring
    # the same edge twice. The sections exclude nose leather and guard hairs.
    lines = intersections(tri, np.roll(tri, -1, axis=1), 0, 0.001).reshape(-1, 2, 3)
    points = lines.reshape(-1, 3)
    tip = points[points[:, 1] > 1.23, 2].max()
    station = (EYE_Z + EYE_RADIUS + tip) / 2
    hits = intersections(lines[:, 0], lines[:, 1], 2, station)
    thickness = np.ptp(hits[hits[:, 1] > 1.23, 1])
    chest, belly = [
        intersections(lines[:, 0], lines[:, 1], 1, y)[:, 2].max() for y in (1.055, 0.69)
    ]
    return np.array([thickness, tip, chest, belly])


def verify_groom():
    with Image.open(HERE / "groom" / "ear-sss.png") as im:
        assert im.mode == "RGB" and im.size == (2048, 2048)
        packed = np.asarray(im)

    def sample(chart, u, v):
        x, y = (uv_for(chart, np.array([u, v])) * 2048).astype(int)
        return packed[y, x].astype(float) / 255

    assert sample("ear", 0.5, 0.5)[0] > 0.4
    assert sample("ear", 0.92, 0.5)[1] >= 0.9
    assert sample("tail", 0.5, 0.55)[1] >= 0.90
    assert sample("body", 0.5, 0.44)[1] >= 0.90
    assert sample("head", 0.5, 0.695)[1] < 0.21
    assert sample("arm", 0.5, 0.91)[1] < 0.20
    assert 0.58 < sample("head", 0.5, 0.21)[1] < 0.77
    assert packed[:, :, 2].min() >= 127 and packed[:, :, 2].max() >= 221


def verify():
    verify_groom()
    models = [
        open_glb(HERE / (name + ".glb"))
        for name in (
            "hearthling",
            "hearthling_lod1",
            "hearthling_lod2",
            "hearthling_elder",
        )
    ]
    for model in models:
        verify_throat(*model)
    d, b = models[0]
    from build_hearthling_hero import BASE, ROOT

    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / "reference.glb"
        path = (HERE / "hearthling.glb").relative_to(ROOT).as_posix()
        source.write_bytes(
            subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT)
        )
        old, old_buf = open_glb(source)
        source.write_bytes(
            subprocess.check_output(["git", "show", f"bff91141:{path}"], cwd=ROOT)
        )
        previous = open_glb(source)
        before, after = [
            profile_measurements(*model) for model in (previous, models[0])
        ]
        print(
            "Sagittal coat (m): muzzle thickness, projection from origin, chest, belly",
            before.round(4),
            after.round(4),
        )
        # A deeper muzzle must carry a lower jaw, beyond simply moving the nose.
        assert 1.48 <= after[0] / before[0] <= 1.72
        assert after[1] > before[1] and after[2] > before[2] and after[3] < before[3]
    assert old["nodes"] == d["nodes"] and old["scenes"] == d["scenes"]
    old_skin, skin = old["skins"][0], d["skins"][0]
    assert old_skin["joints"] == skin["joints"] and len(skin["joints"]) == 34
    assert (
        attribute(old, old_buf, old_skin["inverseBindMatrices"]).tobytes()
        == attribute(d, b, skin["inverseBindMatrices"]).tobytes()
    )
    assert len(old["animations"]) == len(d["animations"]) == 3
    for a, z in zip(old["animations"], d["animations"], strict=True):
        assert a["name"] == z["name"] and a["channels"] == z["channels"]
        for left, right in zip(a["samplers"], z["samplers"], strict=True):
            assert left.get("interpolation") == right.get("interpolation")
            for key in ("input", "output"):
                assert (
                    attribute(old, old_buf, left[key]).tobytes()
                    == attribute(d, b, right[key]).tobytes()
                )
    for child, buf in models[1:]:
        for key in ("nodes", "skins", "animations", "scenes"):
            assert d[key] == child[key], key
        keys = {d["skins"][0]["inverseBindMatrices"]}
        for a in d["animations"]:
            for s in a["samplers"]:
                keys.update((s["input"], s["output"]))
        for k in keys:
            assert np.array_equal(attribute(d, b, k), attribute(child, buf, k))
    results = []
    for clip, t in [
        (None, 0),
        *(
            (i, float(attribute(d, b, a["samplers"][0]["input"]).max()) * p)
            for i, a in enumerate(d["animations"])
            for p in (0.26, 0.68)
        ),
    ]:
        skinned = [
            pose(n, buf, None if clip is None else n["animations"][clip], t)
            for n, buf in models[:3]
        ]
        for angle in (0, 0.59, 1.57):
            masks = [silhouette(*parts, angle) for parts in skinned]
            iou = [
                float((masks[0] & m).sum() / (masks[0] | m).sum()) for m in masks[1:]
            ]
            results.append(iou)
        print(
            "clip",
            d["animations"][clip]["name"] if clip is not None else "bind",
            round(t, 3),
            "silhouette IoU",
            np.round(results[-3:], 3).tolist(),
        )
    print(
        "minimum",
        np.round(np.min(results, 0), 4),
        "mean",
        np.round(np.mean(results, 0), 4),
    )
    assert np.all(np.min(results, 0) > [0.93, 0.85])
    for n in ("hearthling_lod1", "hearthling_lod2"):
        doc, _ = open_glb(HERE / (n + ".glb"))
        assert doc["extensions"]["KHR_materials_variants"]["variants"] == [
            {"name": "Elder"}
        ]
        for p in doc["meshes"][0]["primitives"]:
            variant = p["extensions"]["KHR_materials_variants"]["mappings"][0]
            texture = doc["materials"][variant["material"]]["pbrMetallicRoughness"][
                "baseColorTexture"
            ]
            assert (
                len(doc["materials"]) == 12 and variant["material"] == p["material"] + 6
            )
            image = doc["images"][doc["textures"][texture["index"]]["source"]]["uri"]
            cutout = doc["materials"][p["material"]].get("alphaMode") == "MASK"
            assert image == (
                "groom/guard-hairs.png" if cutout else "groom/elder-albedo.png"
            )


if __name__ == "__main__":
    verify()

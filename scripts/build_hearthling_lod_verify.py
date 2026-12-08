"""Check the shipping skins and projected silhouettes at representative clip samples."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp

from build_hearthling_distance import HERE, attribute, open_glb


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
        faces.append(attribute(doc, buf, p["indices"]).reshape(-1, 3) + offset)
        offset += len(v)
    return np.concatenate(verts), np.concatenate(faces)


def silhouette(v, faces, angle):
    x = v[:, 0] * np.cos(angle) + v[:, 2] * np.sin(angle)
    y = v[:, 1] - 0.12 * (-v[:, 0] * np.sin(angle) + v[:, 2] * np.cos(angle))
    xy = np.rint(np.c_[150 + x * 77, 227 - y * 77]).astype(int)
    im = Image.new("1", (320, 270))
    draw = ImageDraw.Draw(im)
    for t in xy[faces].reshape(-1, 6).tolist():
        draw.polygon(t, fill=1)
    return np.asarray(im)


def verify():
    models = [
        open_glb(HERE / (name + ".glb"))
        for name in (
            "hearthling",
            "hearthling_lod1",
            "hearthling_lod2",
            "hearthling_elder",
        )
    ]
    d, b = models[0]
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
            masks = [silhouette(v, f, angle) for v, f in skinned]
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
            assert doc["textures"][texture["index"]]["source"] == 1


if __name__ == "__main__":
    verify()

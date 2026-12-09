"""Build the skinned Hearthling using the approved animation and inverse-bind bytes."""

import copy
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from build_hearthling_distance import HERE, open_glb
from build_hearthling_features import (
    eyes,
    features,
    furnishings,
    orbital_details,
    paw_details,
    whiskers,
)
from build_hearthling_groom import smooth, uv_for
from build_hearthling_sculpt import (
    body,
    conform_profile,
    ears,
    head,
    normals,
    socket_radius,
    tail,
    unit,
)
from finished_island_glb import save

BASE = "61df1be9bcf4e2d6974de29bb8be82c1a9c6c696"
ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.gettempdir()) / "hearthling-v2-bake"
TMP.mkdir(exist_ok=True)
GROOM_HINT = {
    "flow": "groom/fur-flow.png",
    "flow_encoding": "linear RG signed unit direction in glTF tangent space, B coat coverage",
    "ear_thickness": "groom/ear-sss.png",
    "thickness_encoding": "linear RGB: R ear thinness (1 = translucent); G normalized fur length; B clump-length variation 0.5-1.0",
    "texCoord": 0,
}


def materials(elder, lod):
    mats = []

    def m(name, rough=1, base=0):
        p = dict(roughnessFactor=rough, metallicFactor=0)
        if base is not None:
            p["baseColorTexture"] = dict(index=base)
        mat = dict(name=name, pbrMetallicRoughness=p, doubleSided=False)
        mats.append(mat)
        return mat

    main = m("Hearthling | vertex-colored coat")
    main.update(
        normalTexture=dict(index=1, scale=0.88),
        occlusionTexture=dict(index=2, strength=0.73),
        extras=GROOM_HINT,
    )
    main["pbrMetallicRoughness"]["metallicRoughnessTexture"] = dict(index=2)
    main["extensions"] = {
        "KHR_materials_sheen": dict(
            sheenColorFactor=[0.13, 0.075, 0.045], sheenRoughnessFactor=0.77
        ),
        "KHR_materials_anisotropy": dict(
            anisotropyStrength=0.25, anisotropyTexture=dict(index=3)
        ),
    }
    m("unused")
    nose = m("Hearthling | brows and tuft shadows", 0.30)
    nose.update(normalTexture=dict(index=1, scale=0.88))
    m("Hearthling | mouth and nose", 0.79)
    iris = m("Hearthling | spherical eyes", 0.17)
    iris["extensions"] = {
        "KHR_materials_clearcoat": dict(
            clearcoatFactor=0.17, clearcoatRoughnessFactor=0.045
        )
    }
    iris["extensions"]["KHR_materials_ior"] = dict(ior=1.25)
    lid = m("Hearthling | cream", 0.85)
    lid["normalTexture"] = dict(index=1, scale=0.42)
    cornea = m("Hearthling | cornea", 0.055, None)
    cornea.update(
        alphaMode="BLEND",
        extensions={
            "KHR_materials_ior": dict(ior=1.376),
            "KHR_materials_clearcoat": dict(
                clearcoatFactor=1.0, clearcoatRoughnessFactor=0.045
            ),
        },
    )
    cornea["pbrMetallicRoughness"]["baseColorFactor"] = [0.015, 0.012, 0.009, 0.045]
    cards = m("Hearthling | warm ochre", 0.91, 4)
    cards.update(
        alphaMode="MASK",
        alphaCutoff=0.20,
        doubleSided=True,
        extensions={
            "KHR_materials_sheen": dict(
                sheenColorFactor=[0.045, 0.033, 0.024], sheenRoughnessFactor=0.84
            )
        },
    )
    whisk = m("Hearthling | whiskers", 0.78, None)
    whisk["doubleSided"] = True
    return mats


class Export:
    def __init__(self, d, b):
        self.d = {
            k: copy.deepcopy(d[k])
            for k in ("asset", "scene", "scenes", "nodes", "animations", "skins")
        }
        self.d.update(accessors=[], bufferViews=[])
        self.bin = bytearray()
        cache = {}

        def copy_access(i):
            if i not in cache:
                a = copy.deepcopy(d["accessors"][i])
                v = d["bufferViews"][a["bufferView"]]
                off = v.get("byteOffset", 0)
                a["bufferView"] = self.view(b[off : off + v["byteLength"]])
                cache[i] = len(self.d["accessors"])
                self.d["accessors"].append(a)
            return cache[i]

        for s in self.d["skins"]:
            s["inverseBindMatrices"] = copy_access(s["inverseBindMatrices"])
        for clip in self.d["animations"]:
            for sampler in clip["samplers"]:
                for key in ("input", "output"):
                    sampler[key] = copy_access(sampler[key])

    def view(self, raw, target=None):
        self.bin.extend(bytes(-len(self.bin) % 4))
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(raw))
        if target:
            v["target"] = target
        i = len(self.d["bufferViews"])
        self.d["bufferViews"].append(v)
        self.bin.extend(raw)
        return i

    def attr(self, a, indices=False, position=False, normalized=False):
        a = np.ascontiguousarray(a)
        width = 1 if a.ndim == 1 else a.shape[1]
        typ = {
            np.dtype("f4"): 5126,
            np.dtype("u1"): 5121,
            np.dtype("u2"): 5123,
            np.dtype("u4"): 5125,
        }[a.dtype]
        spec = dict(
            bufferView=self.view(a.tobytes(), 34963 if indices else 34962),
            componentType=typ,
            count=len(a),
            type="SCALAR" if width == 1 else f"VEC{width}",
        )
        if position:
            spec.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        if normalized:
            spec["normalized"] = True
        i = len(self.d["accessors"])
        self.d["accessors"].append(spec)
        return i


def serialize(d, b, parts, lod, elder=False):
    e = Export(d, b)
    doc = e.d
    mats = materials(elder, lod)
    keys = sorted(set(p.mat for p in parts))
    doc["materials"] = [mats[k] for k in keys]
    maps = [
        "elder-albedo" if elder else "albedo",
        "fur-normal",
        "roughness-ao",
        "fur-flow",
        "guard-hairs",
    ]
    if lod:
        maps += ["elder-albedo"]
    # Keep image labels stable for Bevy asset discovery. The ear mask is explicitly
    # named in coat extras because core glTF has no subsurface thickness slot.
    doc["images"] = [dict(uri="groom/" + k + ".png", name=k) for k in maps]
    doc["samplers"] = [dict(minFilter=9987, magFilter=9729, wrapS=33071, wrapT=33071)]
    doc["textures"] = [dict(source=i, sampler=0) for i in range(len(maps))]
    prims = []
    tris = 0
    allpos = []
    for mi, k in enumerate(keys):
        packed = []
        follow_profile = []
        faces = []
        count = 0
        for part in (p for p in parts if p.mat == k):
            f = part.faces
            # Wrap longitude behind the character. Triangles with seam-crossing
            # vertices use the padded repeat of that chart, with independent UVs.
            local = part.uv[f].copy()
            if part.tag in ("head", "body", "leg", "arm", "tail"):
                cross = np.ptp(local[:, :, 0], axis=1) > 0.5
                for face in np.flatnonzero(cross):
                    uv = local[face, :, 0]
                    uv[uv < 0.5] += 1.0
                    if uv.mean() > 1:
                        uv -= 1
            uv = local if k in (7, 8) else uv_for(part.tag, local)
            ids = f.ravel()
            data = np.c_[
                part.pos[ids],
                part.norm[ids],
                uv.reshape(-1, 2),
                part.joints[ids],
                part.weights[ids],
            ]
            if k in (0, 7, 8):
                data = np.c_[
                    data,
                    part.tint[ids]
                    if part.tint is not None
                    else np.tile(
                        [0.86, 0.81, 0.72] if k == 8 else [1, 1, 1], (len(ids), 1)
                    ),
                ]
            # Welding across a UV seam would smear the normal map, but UV-identical
            # corners of quad rings and cards can use the same skinned vertex.
            unique, rev = np.unique(data.astype("<f4"), axis=0, return_inverse=True)
            packed.append(unique)
            if k == 8:
                follow_profile.append(np.full(len(unique), part.tag != "vibrissa"))
            faces.append(rev + count)
            count += len(unique)
        data = np.vstack(packed)
        if k == 2:
            # Keep the leather cap round while seating it above the paired pads.
            pivot = np.array([0, 1.489, 0.476])
            scale = np.array([1.12, 1.12, 1.08])
            data[:, :3] = (data[:, :3] - pivot) * scale + pivot + [0, 0.019, 0.030]
            normal = data[:, 3:6] / scale
            data[:, 3:6] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        elif k == 8:
            attached = np.concatenate(follow_profile)
            data[attached, :3], data[attached, 3:6] = conform_profile(
                data[attached, :3], data[attached, 3:6]
            )
        elif k not in (4, 5, 6):
            data[:, :3], data[:, 3:6] = conform_profile(data[:, :3], data[:, 3:6])
        ind = np.concatenate(faces)
        if k == 0:
            # Average the finished bridge triangles while retaining the authored
            # socket normals and the split UV normals elsewhere on the coat.
            x, y, z = data[:, :3].T
            bridge = (
                smooth(0.15, 0.25, z)
                * (1 - smooth(0.12, 0.21, abs(x)))
                * smooth(1.36, 1.44, y)
                * (1 - smooth(1.76, 1.84, y))
                * smooth(1.05, 1.30, socket_radius(x, y))
            )[:, None]
            surface = normals(data[:, :3], ind.reshape(-1, 3))
            data[:, 3:6] = unit(data[:, 3:6] * (1 - bridge) + surface * bridge)
        norm = data[:, 3:6]
        bad = np.linalg.norm(norm, axis=1) < 0.99
        if bad.any():
            raise ValueError(("invalid normal", k, bad.sum()))
        attr = {
            "POSITION": e.attr(data[:, :3], position=True),
            "NORMAL": e.attr(norm),
            "TEXCOORD_0": e.attr(data[:, 6:8]),
            "JOINTS_0": e.attr(
                np.where(data[:, 12:16] > 0, data[:, 8:12], 0).astype("u1")
            ),
            "WEIGHTS_0": e.attr(data[:, 12:16]),
        }
        if k in (0, 7, 8):
            attr["COLOR_0"] = e.attr(
                np.uint8(
                    np.rint(
                        np.c_[np.clip(data[:, 16:19], 0, 1), np.ones(len(data))] * 255
                    )
                ),
                normalized=True,
            )
        p = dict(
            attributes=attr,
            indices=e.attr(ind.astype("u2" if count < 65536 else "u4"), indices=True),
            material=mi,
        )
        if lod:
            variant = copy.deepcopy(mats[k])
            variant["name"] += " - elder"
            if k != 7:
                variant["pbrMetallicRoughness"]["baseColorTexture"]["index"] = 5
            idx = len(doc["materials"])
            doc["materials"].append(variant)
            p["extensions"] = {
                "KHR_materials_variants": {
                    "mappings": [{"material": idx, "variants": [0]}]
                }
            }
        prims.append(p)
        tris += len(ind) // 3
        allpos.append(data[:, :3])
    doc["extensionsUsed"] = sorted(
        {k for m in doc["materials"] for k in m.get("extensions", {})}
    )
    if lod:
        assert len(keys) == 6 and len(doc["materials"]) == 12
        doc["extensionsUsed"].append("KHR_materials_variants")
        doc["extensions"] = {
            "KHR_materials_variants": {"variants": [{"name": "Elder"}]}
        }
    doc["meshes"] = [dict(name=d["meshes"][0]["name"], primitives=prims)]
    doc["buffers"] = [dict(byteLength=len(e.bin))]
    name = (
        "hearthling_elder"
        if elder
        else ("hearthling" if not lod else f"hearthling_lod{lod}")
    )
    save(doc, e.bin, HERE / (name + ".glb"))
    points = np.vstack(allpos)
    print(name, tris, len(prims), "bounds", points.min(0), points.max(0), flush=True)
    return tris, float(np.ptp(points[:, 1]))


def build():
    original = TMP / "before.glb"
    original.write_bytes(
        subprocess.check_output(
            [
                "git",
                "show",
                BASE + ":" + (HERE / "hearthling.glb").relative_to(ROOT).as_posix(),
            ],
            cwd=ROOT,
        )
    )
    d, b = open_glb(original)
    for lod in range(3):
        skull = head(lod)
        main = [*body(d, b, lod, skull), *ears(lod, -1), *ears(lod, 1), tail(lod)]
        face = [
            *orbital_details(skull, lod),
            *paw_details(main, lod),
            *eyes(lod, -1),
            *eyes(lod, 1),
            *features(d, b, lod, skull),
            *whiskers(skull, lod),
        ]
        groom = furnishings(main, lod)
        _, h = serialize(d, b, main + face + groom, lod)
        if lod == 0:
            serialize(d, b, main + face + furnishings(main, lod, True), 0, True)
            path = HERE / "life-stages.json"
            life = json.loads(path.read_text())
            life["source_rest_height_m"] = round(h, 6)
            for name, headscale, earscale, spine in [
                ("Baby", [1.15, 1.115, 1.14], [1.10, 1.12, 1.1], [1.09, 0.97, 1.07]),
                (
                    "Child",
                    [1.085, 1.065, 1.08],
                    [1.06, 1.08, 1.06],
                    [1.045, 0.985, 1.045],
                ),
            ]:
                life["stages"][name].update(head=headscale, ears=earscale, spine=spine)
            path.write_text(
                json.dumps(life, indent=2) + "\n", encoding="utf-8", newline="\n"
            )


if __name__ == "__main__":
    build()

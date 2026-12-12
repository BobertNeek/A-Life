"""Bake the Dapple silhouette onto the spring-fur rig, preserving skin, UVs and clips.

Run from the repository root with Python and NumPy. Both source sculptures
are pinned to their authored revisions so repeated bakes never compound.
"""

import subprocess
import json
import struct

import numpy as np
from pathlib import Path


def read(b):
    size = struct.unpack_from("<I", b, 12)[0]
    d = json.loads(b[20 : 20 + size])
    return d, bytearray(b[28 + size :])


def arr(d, blob, i):
    a = d["accessors"][i]
    v = d["bufferViews"][a["bufferView"]]
    assert "byteStride" not in v
    return np.ndarray(
        (a["count"], {"VEC2": 2, "VEC3": 3, "VEC4": 4, "SCALAR": 1}[a["type"]]),
        dtype={5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]],
        buffer=blob,
        offset=a.get("byteOffset", 0) + v.get("byteOffset", 0),
    )


def skin(d, blob, q):
    a = q["attributes"]
    bones = [d["nodes"][j]["name"] for j in d["skins"][0]["joints"]]
    ids = arr(d, blob, a["JOINTS_0"])
    weights = arr(d, blob, a["WEIGHTS_0"])
    return np.array(bones)[ids], weights


ROOT = Path("crates/alife_game_app/assets/creatures/hearthling")


def source(revision, name):
    return read(
        subprocess.check_output(
            ["git", "show", f"{revision}:{(ROOT / name).as_posix()}"]
        )
    )


def profile(doc, data):
    """Transfer the donor's actual normalized ear, cheek and tail dimensions."""
    q = doc["meshes"][0]["primitives"][0]
    pos = arr(doc, data, q["attributes"]["POSITION"])
    joints, weights = skin(doc, data, q)
    labels = joints[np.arange(len(pos)), weights.argmax(axis=1)]
    height = pos[:, 1].max()

    def points(region):
        return pos[labels == region] / height

    ear = np.ptp(points("ear.L"), axis=0)
    face = np.ptp(points("head"), axis=0)
    widths = []
    for k in range(5):
        q = points(f"tail.{k:02d}")
        # Minor principal axis measures thickness across the curling tail.
        _, axes = np.linalg.eigh(np.cov(q.T))
        widths.append(np.ptp(q @ axes[:, 0]) * 0.5)
    return ear, face, np.array(widths)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def fit(doc, data, donor, base):
    ear, face, tail = donor
    q = doc["meshes"][0]["primitives"][0]
    # Neutral centre line of the panda rig, in metres from root to tip.
    line = np.array(
        [
            [0.071, 0.231, -0.082],
            [0.146, 0.207, -0.169],
            [0.229, 0.219, -0.236],
            [0.272, 0.302, -0.262],
            [0.265, 0.406, -0.263],
            [0.268, 0.478, -0.255],
            [0.315, 0.586, -0.336],
        ]
    )
    steps = np.diff(line, axis=0)

    def deform(pos, tail_weight, ear_weight):
        x, y, z = pos.T
        dx = abs(x)
        out = pos.copy()
        upper = np.clip((y - 0.49) / 0.16, 0, 1)
        # Shorter, broader face. Keep the whiskers, eyelids, iris, teeth and
        # nose in one continuous coordinate field so contact surfaces coincide.
        cheek = np.exp(-(((y - 0.653) / 0.094) ** 2)) * upper
        cheek_width = np.clip(face[0] / base[0], 1.04, 1.23)
        out[:, 0] *= 1 + (cheek_width - 1) * cheek * 0.68
        out[:, 1] -= np.maximum(y - 0.57, 0.0) * 0.057
        out[:, 2] -= 0.20 * np.maximum(z - 0.133, 0.0) * upper
        # Compress the entire socket, including animated lids, around the
        # globe. Ease the change into the cheek so no open rim is left behind.
        radius = np.sqrt(
            ((dx - 0.080) / 0.055) ** 2
            + ((y - 0.725) / 0.049) ** 2
            + ((z - 0.137) / 0.073) ** 2
        )
        socket = np.clip((1.70 - radius) / 0.69, 0, 1)
        socket *= socket * (3 - 2 * socket)
        out[:, 0] -= np.sign(x) * (dx - 0.080) * 0.055 * socket
        out[:, 1] -= ((y - 0.725) * 0.13 + 0.003) * socket
        out[:, 2] -= ((z - 0.137) * 0.29 + 0.007) * socket
        brow = np.exp(
            -(((dx - 0.084) / 0.062) ** 2)
            - ((y - 0.78) / 0.023) ** 2
            - ((z - 0.13) / 0.07) ** 2
        )
        out[:, 2] += 0.006 * brow
        # Round the crown and fan ears out around their existing attachment.
        tip = np.clip((y - 0.77) / 0.23, 0.0, 1.0) * ear_weight
        out[:, 1] -= (0.25 - ear[1]) * 0.27 * tip
        out[:, 0] += (
            np.sign(x) * tip * (ear[0] * 0.25 - 0.26 * np.maximum(dx - 0.23, 0.0))
        )
        out[:, 2] += tip * 0.035
        torso = np.exp(-(((y - 0.383) / 0.143) ** 2)) * np.clip(1.7 - dx * 4.0, 0, 1)
        out[:, 0] *= 1.0 + torso * 0.087
        out[:, 2] *= 1.0 + torso * 0.092
        out[:, 2] += (
            0.024
            * np.exp(-(((y - 0.034) / 0.048) ** 2))
            * np.clip((z + 0.02) / 0.115, 0, 1)
        )
        # Blend donor cross sections around the existing 6-joint curve. Card
        # tips and underlying skin receive the same bounded radial displacement.
        t = np.zeros(len(pos))
        mask = tail_weight > 0.002
        if mask.any():
            coords = pos[mask]
            u = np.clip(
                ((coords[:, None, :] - line[:-1]) * steps).sum(2)
                / (steps * steps).sum(1),
                0,
                1,
            )
            candidate = line[:-1] + u[:, :, None] * steps
            best = np.argmin(((candidate - coords[:, None, :]) ** 2).sum(2), axis=1)
            ix = np.arange(len(coords))
            phase = (best + u[ix, best]) / len(steps)
            t[mask] = phase
            radial = coords - candidate[ix, best]
            width = np.interp(phase, np.linspace(0.08, 0.92, 5), tail)
            root_fade = np.clip(phase * 5, 0, 1)
            radius = np.linalg.norm(radial, axis=1)
            amount = np.clip(width - 0.038, 0.008, 0.054) * root_fade
            base_offset = unit(radial) * (amount * np.tanh(radius / 0.025))[:, None]
            # The original tail narrows to 17 mm below its tip tuft. Fit the
            # upright section by height so a nearby joint cannot pinch it.
            h = coords[:, 1]
            levels = [0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.61]
            axis_x = np.interp(
                h,
                levels,
                [
                    0.242,
                    0.256,
                    0.274,
                    0.273,
                    0.269,
                    0.262,
                    0.265,
                    0.288,
                    0.30,
                    0.31,
                    0.32,
                ],
            )
            axis_z = np.interp(
                h,
                levels,
                [
                    -0.24,
                    -0.262,
                    -0.272,
                    -0.263,
                    -0.253,
                    -0.25,
                    -0.255,
                    -0.276,
                    -0.297,
                    -0.313,
                    -0.339,
                ],
            )
            ray = coords - np.stack((axis_x, h, axis_z), axis=1)
            r = np.linalg.norm(ray, axis=1)
            core = np.interp(
                h,
                levels,
                [
                    0.040,
                    0.036,
                    0.029,
                    0.024,
                    0.021,
                    0.018,
                    0.022,
                    0.042,
                    0.056,
                    0.046,
                    0.027,
                ],
            )
            taper = np.sqrt(np.clip((0.633 - h) / 0.15, 0, 1))
            profile = np.interp(
                h, [0.22, 0.33, 0.44, 0.55, 0.61], tail[[1, 2, 2, 3, 4]]
            )
            brush = (profile * taper - core) * np.tanh(1.9 * r / core)
            upright = unit(ray) * brush[:, None]
            upright[:, 2] -= np.clip((h - 0.29) * 0.33, 0, 0.075)
            curve = np.clip((h - 0.24) / 0.085, 0, 1)
            curve = (curve * curve * (3 - 2 * curve))[:, None]
            out[mask] += (base_offset * (1 - curve) + upright * curve) * tail_weight[
                mask, None
            ]
        return out, t

    extra = []
    for mesh in doc["meshes"]:
        for q in mesh["primitives"]:
            a = q["attributes"]
            pos = arr(doc, data, a["POSITION"])
            old = pos.copy().astype(float)
            names, weight = skin(doc, data, q)
            # Expand the amber iris over the ellipsoid, preserving the authored
            # texture islands. Taper the displacement to zero behind the globe.
            eyes = (np.char.startswith(names, "Eye.") * weight).sum(1)
            if eyes.any():
                center = np.array([0.085, 0.725, 0.129])
                sign = np.sign(old[:, 0])
                v = old.copy()
                v[:, 0] *= sign
                axes = np.array([0.039, 0.040, 0.035])
                v = (v - center) / axes
                radius = np.linalg.norm(v, axis=1)
                tilt = -0.14
                c, s = np.cos(tilt), np.sin(tilt)
                R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
                v = v @ R.T
                theta = np.arctan2(np.linalg.norm(v[:, :2], axis=1), v[:, 2])
                theta += 0.51 * np.sin(theta) * np.exp(-0.32 * theta**2)
                v[:, :2] = unit(v[:, :2]) * np.sin(theta)[:, None]
                v[:, 2] = np.cos(theta)
                warped_eye = (v @ R) * radius[:, None] * axes + center
                warped_eye[:, 0] *= sign
                old += (warped_eye - old) * eyes[:, None]
                if q["material"] == 1:
                    # Local corneal coordinates stay attached through gaze
                    # animation and permit a filtered reflection at small LODs.
                    iris = old[:, :2] - np.column_stack(
                        (sign * 0.080, np.full(len(old), 0.725))
                    )
                    extra.append((a, (iris / 0.036).astype("<f4")))
            # Soft contact at rest. Keep the lip corners lifted and preserve
            # jaw weights so opening animations can still clear the muzzle.
            jaw = (weight * (names == "Jaw")).sum(1)
            old[:, 1] += jaw * (0.030 + 0.007 * np.clip(abs(old[:, 0]) / 0.06, 0, 1))
            tw = (np.char.startswith(names, "Tail.") * weight).sum(1)
            ew = (np.char.startswith(names, "Ear") * weight).sum(1)
            warped, t = deform(old, tw, ew)
            # Transport the authored normals, tangents and blink deltas.
            jac = np.stack(
                [
                    (deform(old + delta, tw, ew)[0] - warped) * 10000
                    for delta in np.eye(3) * 0.0001
                ],
                axis=2,
            )

            def apply(values, matrix=jac):
                return np.einsum("nij,nj->ni", matrix, values)

            normal = arr(doc, data, a["NORMAL"])
            # Cofactors are stable at the very tip of the brush.
            cof = np.cross(np.roll(jac, 1, axis=2), np.roll(jac, 2, axis=2), axis=1)
            # Keep corneal highlights on the new convex surface.
            if eyes.any():
                eye_normal = (
                    warped_eye
                    - center * np.column_stack((sign, np.ones((len(sign), 2))))
                ) / (axes**2)
                normal[:] = unit(
                    normal * (1 - eyes[:, None]) + unit(eye_normal) * eyes[:, None]
                )
            normal[:] = unit(apply(normal, -cof))
            if "TANGENT" in a:
                tangents = arr(doc, data, a["TANGENT"])
                tangents[:, :3] = unit(apply(tangents[:, :3]))
            neutral = warped.copy()
            for target in q.get("targets", []):
                delta = arr(doc, data, target["POSITION"])
                delta[:] = deform(old + delta, tw, ew)[0] - neutral
                # The shell follows the convex cornea. Bias the partially
                # closed rest pose, retaining full travel at blink weight 1.
                slide = np.clip(abs(delta[:, 1]) / 0.016, 0, 1)
                delta[:, 2] += 0.009 * slide
                rest = np.where(delta[:, 1] < 0, 0.21, 0.25)
                warped += delta * rest[:, None]
                delta *= 1.0 - rest[:, None]
                doc["accessors"][target["POSITION"]].update(
                    min=delta.min(0).tolist(), max=delta.max(0).tolist()
                )
            pos[:] = warped
            doc["accessors"][a["POSITION"]].update(
                min=pos.min(0).tolist(), max=pos.max(0).tolist()
            )
            if q["material"] in (0, 4):
                # Stable rest-space coat coordinates for the marking shader.
                # x is longitudinal tail position, y isolates chest and chin.
                x, y, z = old.T
                bib = np.exp(-((x / 0.107) ** 2) - ((y - 0.45) / 0.222) ** 2) * np.clip(
                    (z - 0.07) * 14, 0, 1
                )
                # Negative coordinates carry the ivory brow/cheek and dark
                # tear stripe. They never overlap positive tail and bib zones.
                dx = abs(x)
                front = np.clip((z - 0.055) * 16, 0, 1)

                def patch(cx, cy, rx, ry):
                    return np.exp(-(((dx - cx) / rx) ** 2) - ((y - cy) / ry) ** 2)

                brow = patch(0.084, 0.785 + 0.12 * (dx - 0.084), 0.037, 0.021)
                ruff = patch(0.143, 0.658 + 0.35 * (dx - 0.143), 0.071, 0.040)
                ivory = np.maximum(brow, ruff) * front
                shadow = patch(0.083, 0.721, 0.067, 0.048)
                streak = patch(0.085 - 0.46 * (y - 0.7), 0.683, 0.018, 0.046)
                mask = np.maximum(shadow, streak) * front
                extra.append(
                    (a, np.stack((t * tw - ivory, bib - mask), axis=1).astype("<f4"))
                )
    for a, uv in extra:
        a["TEXCOORD_1"] = len(doc["accessors"])
        doc["accessors"].append(
            dict(
                bufferView=len(doc["bufferViews"]),
                componentType=5126,
                count=len(uv),
                type="VEC2",
            )
        )
        doc["bufferViews"].append(
            dict(buffer=0, byteOffset=len(data), byteLength=uv.nbytes, target=34962)
        )
        data = data + uv.tobytes()
    doc["buffers"][0]["byteLength"] = len(data)
    return data


def bake():
    path = ROOT.parents[1] / "production_voxel_v1/production_asset_manifest.json"
    manifest = json.loads(path.read_bytes())
    donor = profile(*source("c0fe074a", "hearthling.glb"))
    reference, data = source("d7d120c1", "hearthling.glb")
    primitive = reference["meshes"][0]["primitives"][0]
    pos = arr(reference, data, primitive["attributes"]["POSITION"])
    labels, w = skin(reference, data, primitive)
    base = np.ptp(pos[labels[np.arange(len(pos)), w.argmax(1)] == "Head"], axis=0)
    for file in sorted(ROOT.glob("hearthling*.glb")):
        doc, blob = source("d7d120c1", file.name)
        blob = fit(doc, blob, donor, base)
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        header = struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(js) + len(blob), len(js), b"JSON"
        )
        payload = header + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob
        file.write_bytes(payload)
        digest = 0xCBF29CE484222325
        for byte in payload:
            digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        entry = next(
            e for e in manifest["entries"] if e["local_path"] == file.as_posix()
        )
        entry.update(size_bytes=len(payload), digest=f"fnv1a64:{digest:016x}")
        entry["generator"].update(
            config_path="scripts/fit_hearthling.py",
            date="2026-12-12",
            tool="Hearthling shared skinned mesh fit",
        )
        print(file.name, len(payload))
    path.write_bytes(
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    )


if __name__ == "__main__":
    bake()

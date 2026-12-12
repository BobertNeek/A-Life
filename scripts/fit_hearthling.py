"""Bake the Dapple silhouette onto the spring-fur rig, preserving skin, UVs and clips.

Run from the repository root with Python and NumPy. Both source sculptures
are pinned to their authored revisions so repeated bakes never compound.
"""

import json
import struct
import subprocess
from pathlib import Path

import numpy as np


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


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def curve(points, t):
    """Position and tangent on a uniform Catmull-Rom spline."""
    n = len(points) - 1
    i = np.clip(np.floor(t).astype(int), 0, n - 1)
    f = (t - i)[:, None]
    padded = np.vstack(
        [2 * points[0] - points[1], points, 2 * points[n] - points[n - 1]]
    )
    a, b, c, d = (padded[i + j] for j in range(4))
    u = 0.5 * (c - a)
    v = a - 2.5 * b + 2 * c - 0.5 * d
    w = 0.5 * (d - a) + 1.5 * (b - c)
    return b + f * (u + f * (v + f * w)), u + f * (2 * v + 3 * f * w)


# Centre lines in the local bind pose, measured in millimetres. Project the
# donor onto a single swept cross section all the way through the tail bend.
BRUSH_SOURCE = (
    np.array(
        [
            [72, 233, -81],
            [107, 213, -122],
            [153, 199, -159],
            [197, 201, -196],
            [232, 220, -228],
            [258, 255, -259],
            [273, 302, -271],
            [270, 354, -265],
            [264, 406, -254],
            [263, 445, -252],
            [270, 481, -258],
            [288, 523, -279],
            [317, 572, -329],
            [340, 612, -366],
        ]
    )
    / 1000
)

BRUSH_POSE = (
    np.array(
        [
            [72, 233, -81],
            [105, 214, -132],
            [146, 206, -178],
            [188, 214, -219],
            [221, 234, -254],
            [247, 266, -282],
            [275, 307, -301],
            [293, 354, -314],
            [307, 408, -322],
            [320, 459, -325],
            [334, 507, -321],
            [357, 550, -308],
            [389, 588, -283],
            [429, 619, -250],
        ]
    )
    / 1000
)


def brush_points(pos, donor):
    # Seed a continuous footpoint from the nearest knot. All surface layers
    # share the same warp, including card tips outside the skin.
    t = np.argmin(((pos[:, None, :] - BRUSH_SOURCE) ** 2).sum(2), axis=1).astype(float)
    for _ in range(5):
        p, d = curve(BRUSH_SOURCE, t)
        t += np.clip(((pos - p) * d).sum(1) / (d * d).sum(1), -0.8, 0.8)
    p, d = curve(BRUSH_SOURCE, t)
    target, axis = curve(BRUSH_POSE, t)
    radial = pos - p
    # Minimal rotation from donor tangent to the new tangent.
    d, axis = unit(d), unit(axis)
    k = np.cross(d, axis)
    turn = np.cross(k, radial)
    radial += turn + np.cross(k, turn) / (1 + (d * axis).sum(1, keepdims=True))
    # Smooth widths along the whole curve. Retain the asymmetry of the
    # tuft without blowing up the unevenness of the narrow underlying core.
    core, _ = curve(
        np.array([20, 25, 33, 32, 26, 24, 24, 21, 18, 18, 28, 51, 44, 27])[:, None]
        / 1000,
        t,
    )
    width, _ = curve(
        np.array([22, 38, 56, 72, 88, 101, 112, 119, 121, 116, 103, 83, 59, 26])[
            :, None
        ]
        / 1000,
        t,
    )
    phase = np.clip(t / 12.6, 0, 1)
    radius = np.linalg.norm(radial, axis=1, keepdims=True)
    profile = np.interp(phase, np.linspace(0.08, 0.92, 5), donor)[:, None]
    width *= 0.83 + 0.17 * profile / 0.108
    # Suppress the donor's ridged cross sections, retaining the strands
    # outside the underlying skin. Ease back to the original root and cap.
    brush = np.maximum(width, 0) * np.tanh(3.5 * radius / np.maximum(0.012, core))
    brush += (radius - core) * 0.22
    mix = smooth(t[:, None] / 2.0) * smooth((13.55 - t[:, None]) / 1.0)
    result = target + unit(radial) * (radius + mix * (np.maximum(brush, 0) - radius))
    return result, phase


def fit(doc, data, donor, base):
    ear, face, tail = donor
    q = doc["meshes"][0]["primitives"][0]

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
        # A round, raised pinna with an uninterrupted rim. Shorten the
        # diagonal point most strongly at its tip and keep the base seated.
        ex = dx - 0.180
        ey = y - 0.782
        along = 0.70 * ex + 0.714 * ey
        across = 0.714 * ex - 0.70 * ey
        cap = smooth((along - 0.088) / 0.152)
        pad = smooth((along + 0.048) / 0.145)
        curl = along - cap * (0.14 - ear[1]) - pad * 1.77 * across**2
        fan = across * (1.0 + 0.08 * pad)
        ear_mix = smooth(ear_weight / 0.55)
        out[:, 0] += np.sign(x) * (0.555 * curl + 0.832 * fan - ex) * ear_mix
        out[:, 1] += (0.832 * curl - 0.555 * fan - ey) * ear_mix
        out[:, 2] += (0.028 * pad + 0.21 * ex - 0.08 * z) * ear_mix
        # Round out the cheeks around the socket and blend into the ruff.
        jowl = np.exp(-(((y - 0.646) / 0.080) ** 2)) * smooth((dx - 0.075) / 0.099)
        out[:, 0] += np.sign(x) * 0.018 * jowl
        out[:, 2] += 0.018 * jowl * smooth((z - 0.021) / 0.11)
        crest = smooth((y - 0.83) / 0.14) * (1 - ear_mix)
        out[:, 1] -= 0.024 * crest
        out[:, 0] *= 1.0 + 0.04 * crest
        # Plush toes and lower legs keep their planted sole height.
        paw = 1 - smooth((y - 0.03) / 0.104)
        out[:, 0] += 0.19 * (x - np.sign(x) * 0.142) * paw
        out[:, 2] += 0.010 * paw * smooth((z - 0.07) / 0.080)
        out[:, 1] += 0.011 * paw * smooth(y / 0.038)
        torso = np.exp(-(((y - 0.383) / 0.143) ** 2)) * np.clip(1.7 - dx * 4.0, 0, 1)
        out[:, 0] *= 1.0 - torso * 0.029
        out[:, 2] *= 1.0 - torso * 0.036
        out[:, 2] += (
            0.024
            * np.exp(-(((y - 0.034) / 0.048) ** 2))
            * np.clip((z + 0.02) / 0.115, 0, 1)
        )
        # Relax the paws away from the belly without shifting the elbows.
        wrist = smooth((z - 0.084) / 0.075) * smooth((dx - 0.075) / 0.085)
        wrist *= np.exp(-(((y - 0.294) / 0.104) ** 2))
        out[:, 0] += np.sign(x) * 0.022 * wrist
        out[:, 1] -= 0.012 * wrist
        out[:, 2] += 0.014 * wrist
        t = np.zeros(len(pos))
        mask = tail_weight > 0.002
        if mask.any():
            brush, t[mask] = brush_points(pos[mask], tail)
            out[mask] += (brush - out[mask]) * smooth(tail_weight[mask, None] / 0.65)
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

                def patch(cx, cy, rx, ry, dx=dx, y=y):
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
            {
                "bufferView": len(doc["bufferViews"]),
                "componentType": 5126,
                "count": len(uv),
                "type": "VEC2",
            }
        )
        doc["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": len(data),
                "byteLength": uv.nbytes,
                "target": 34962,
            }
        )
        data = data + uv.tobytes()
    doc["buffers"][0]["byteLength"] = len(data)
    return data


def layer_locks(doc, data):
    """Comb the hero forelock and chest into the existing hair-card draw."""
    q = next((p for p in doc["meshes"][0]["primitives"] if p["material"] == 4), None)
    if q is None:
        return data
    a = q["attributes"]
    skin_ids = doc["skins"][0]["joints"]
    bones = [doc["nodes"][i]["name"] for i in skin_ids]
    rng = np.random.default_rng(1029)
    strands = []

    def tuft(start, bend, tip, width, count, mane=False):
        for i in range(count):
            # Independent arcs, fine tapered flyaways over a broad undercoat.
            arc = np.array([start, bend, tip], float)
            amount = 1 if i == 0 else rng.uniform(0.24, 0.84)
            arc[:, 0] += rng.uniform(-0.46, 0.46) * width
            arc[:, 1] += rng.uniform(-0.18, 0.18) * width
            arc[:, 2] += rng.uniform(-4, 4)
            arc[2] += rng.normal(size=3) * [9, 8, 4]
            arc[1, 2] += (1 - amount) * 9
            strands.append((arc * 0.001, amount * width * 0.001, mane))

    for side in [-1, 1]:
        # Follow the brow up, then turn out past the ears, mirrored in the bind
        # pose. The two skull controls break this symmetry on each individual.
        for dx in [0, 34, 68, 99]:
            tuft(
                [side * dx, 821, 101],
                [side * (dx + 14), 880, 169 - dx * 0.13],
                [side * (dx + 81), 875 + dx * 0.33, 91 - dx * 0.16],
                53,
                5,
            )
        for dx in [5, 43, 80]:
            tuft(
                [side * dx, 853, 96],
                [side * (dx - 8), 935, 143 - dx * 0.26],
                [side * (dx + 69), 936 - dx * 0.25, 34],
                38,
                4,
            )
        tuft(
            [side * 132, 811, 104], [side * 178, 864, 155], [side * 203, 841, 81], 47, 5
        )
        # Unequal curved bangs break the straight edge at the forehead.
        for dx in [10, 51, 87]:
            tuft(
                [side * dx, 875, 107],
                [side * (dx + 32), 843, 175],
                [side * (dx + 83), 787 + side * 12, 124],
                40,
                5,
            )
        # Locks grow down towards the sternum. Their entire length follows
        # the mantle, contracting under the jaw where there is no full mane.
        for dx in [0, 34, 70, 107, 145]:
            tuft(
                [side * dx, 581, 114],
                [side * (dx + 34), 477 + dx * 0.09, 235 - dx * 0.27],
                [side * (dx + 8), 369 + dx * 0.57, 152 - dx * 0.41],
                53,
                6,
                True,
            )
        for dx in [115, 151]:
            tuft(
                [side * dx, 604, 96],
                [side * (dx + 27), 530, 167],
                [side * (dx + 79), 466, 25],
                55,
                4,
                True,
            )

    arcs = np.stack([s[0] for s in strands])
    widths = np.array([s[1] for s in strands])[:, None, None]
    beard = np.array([s[2] for s in strands])[:, None, None]
    count = len(strands)
    t = np.linspace(0, 1, 7)[None, :, None]
    root, control, tip = (arcs[:, i : i + 1] for i in range(3))
    mid = root * (1 - t) ** 2 + 2 * control * t * (1 - t) + tip * t**2
    along = (control - root) * (1 - t) + (tip - control) * t
    normal = unit(
        np.concatenate(
            [
                mid[:, :, :1] * 2,
                np.where(beard, -0.33, 0.52) + t * 0.20,
                np.ones_like(mid[:, :, :1]),
            ],
            axis=2,
        ).reshape(-1, 3)
    )
    tangent = unit(np.cross(along.reshape(-1, 3), normal))
    span = widths * (0.54 + 0.47 * np.sin(t * np.pi)) * (1 - 0.91 * t**3)
    positions = (
        mid[:, :, None, :]
        + (span * tangent.reshape(count, 7, 3))[:, :, None, :]
        * np.array([-0.5, 0.5])[None, None, :, None]
    )
    xyz = positions.reshape(-1, 3)
    n = len(xyz)
    uv = (
        np.arange(count)[:, None, None, None] % 16 // [1, 4] % 4
        + np.stack(np.meshgrid([0.025, 0.975], 0.975 - 0.95 * t.ravel()), axis=-1)
    ) / 4
    phase = np.broadcast_to(t, (count, 7, 2)).reshape(-1)
    collar = np.repeat(beard.ravel(), 14)
    mix = smooth((xyz[:, 0] + 0.052) / 0.104)
    influence = np.where(
        collar, smooth((0.622 - xyz[:, 1]) / 0.097), smooth((xyz[:, 1] - 0.762) / 0.084)
    )
    joint = np.tile(
        [bones.index(k) for k in ("Locks.L", "Locks.R", "Head", "Mantle")], (n, 1)
    )
    joint[collar, 2] = bones.index("Neck")
    weights = np.column_stack(
        (mix * influence, (1 - mix) * influence, 1 - influence, np.zeros(n))
    )
    weights[collar, :2] = 0
    weights[collar, 3] = influence[collar]
    extra = {
        "POSITION": xyz,
        "NORMAL": normal.repeat(2, axis=0),
        "TANGENT": np.column_stack((tangent.repeat(2, axis=0), np.ones(n))),
        "TEXCOORD_0": uv.reshape(-1, 2),
        "COLOR_0": np.tile([0.28, 0.18, 0.11, 1.0], (n, 1)),
        "TEXCOORD_1": np.column_stack((-2 - phase, 2 + phase)),
        "JOINTS_0": joint,
        "WEIGHTS_0": weights,
    }
    first = doc["accessors"][a["POSITION"]]["count"]
    start = np.arange(count)[:, None, None] * 14 + np.arange(6)[None, :, None] * 2
    indices = (first + start + [0, 2, 1, 1, 2, 3]).reshape(-1, 1)
    for key, index in [*a.items(), ("indices", q["indices"])]:
        old = arr(doc, data, index)
        more = indices if key == "indices" else extra[key]
        out = np.concatenate([old, more.astype(old.dtype)])
        desc = doc["accessors"][index]
        view = doc["bufferViews"][desc["bufferView"]]
        view.update(byteOffset=len(data), byteLength=out.nbytes)
        desc.update(count=len(out))
        if key == "POSITION":
            desc.update(min=out.min(0).tolist(), max=out.max(0).tolist())
        data = data + out.tobytes()
    doc["buffers"][0]["byteLength"] = len(data)
    return data


def rig_groom(doc, data):
    """Split the sculpted hair shell from the face, including at reduced LOD.

    Three local controls deform the shared skin, its shadow and the existing
    spring chains together. The original joint indices and clips stay intact.
    """
    skin_def = doc["skins"][0]
    joints = skin_def["joints"]
    bones = [doc["nodes"][node]["name"] for node in joints]
    inv = doc["accessors"][skin_def["inverseBindMatrices"]]
    offset = doc["bufferViews"][inv["bufferView"]].get("byteOffset", 0)
    matrices = np.frombuffer(data, "<f4", len(joints) * 16, offset).reshape(-1, 4, 4)
    controls = []
    for name, parent, point, chains in (
        ("Locks.L", "Head", [0.043, 0.8, 0.028], ("Crest.L",)),
        ("Locks.R", "Head", [-0.043, 0.8, 0.028], ("Crest.R",)),
        ("Mantle", "Neck", [0, 0.616, 0], ("Beard",)),
    ):
        parent_id = bones.index(parent)
        node = doc["nodes"][joints[parent_id]]
        inverse = matrices[parent_id].copy()
        pivot = (inverse.T @ np.array([*point, 1]))[:3]
        inverse[3, :3] -= pivot
        controls.append(inverse)
        child = {"name": name, "translation": pivot.tolist()}
        for chain in chains:
            key = "Fur." + chain + ".01"
            if key not in bones:
                continue
            index = joints[bones.index(key)]
            if index in node["children"]:
                node["children"].remove(index)
                root = doc["nodes"][index]
                root["translation"] = (np.array(root["translation"]) - pivot).tolist()
                child.setdefault("children", []).append(index)
        node["children"].append(len(doc["nodes"]))
        joints.append(len(doc["nodes"]))
        doc["nodes"].append(child)

    # Find the one connected shell enclosing both the crown and neck. Weld
    # UV seams for this flood alone, leaving normals and fur flow untouched.
    for q in doc["meshes"][0]["primitives"]:
        if q["material"] not in (0, 4):
            continue
        a = q["attributes"]
        p = arr(doc, data, a["POSITION"])
        x, y, _ = p.T
        ids = arr(doc, data, a["JOINTS_0"])
        names, weights = skin(doc, data, q)
        if q["material"] == 0:
            _, weld = np.unique(p.round(5), axis=0, return_inverse=True)
            weld = weld.ravel()
            tris = weld[arr(doc, data, q["indices"]).reshape(-1, 3)]
            part = np.zeros(weld.max() + 1, dtype=bool)
            part[weld[np.argmax(np.where(abs(x) < 0.06, y, -1))]] = True
            while True:
                before = part.sum()
                part[tris[part[tris].any(1)]] = True
                if part.sum() == before:
                    break
            shell = part[weld]
            assert 0.35 < y[shell].min() < 0.43 and y[shell].max() > 0.91
        else:
            # A card's roots and tips share one pigment even as its spring flexes.
            shell = (
                (
                    np.char.startswith(names, "Fur.Crest")
                    | np.char.startswith(names, "Fur.Beard")
                    | np.char.startswith(names, "Fur.Nape")
                    | np.char.startswith(names, "Fur.Ruff")
                )
                & (weights > 0)
            ).any(1)
            tris = arr(doc, data, q["indices"]).reshape(-1, 3)
            while True:
                before = shell.sum()
                shell[tris[shell[tris].any(1)]] = True
                if shell.sum() == before:
                    break
            assert 0 < shell.sum() < len(p)
        u = arr(doc, data, a["TEXCOORD_1"])[:, 0]
        rise = np.clip((y - 0.762) / 0.084, 0, 1)
        drop = np.clip((0.622 - y) / 0.097, 0, 1)
        crown = shell & (rise > 0)
        collar = shell & (drop > 0)
        u[shell] = (
            -2
            - np.clip(np.maximum((y - 0.754) / 0.175, (0.648 - y) / 0.244), 0, 1)[shell]
        )
        for k in np.flatnonzero(crown | collar):
            # Retain the dynamic weights. Split the rigid attachment between
            # adjacent controls with a smooth falloff through the hairline.
            bend = max(rise[k], drop[k])
            bend = float(bend * bend * (3 - 2 * bend))
            influences = {}
            for j, w, label in zip(ids[k], weights[k], names[k]):
                if not w:
                    continue
                share = float(w) * bend if label in ("Head", "Neck") else 0.0
                influences[j] = influences.get(j, 0.0) + w - share
                if share:
                    left = float(np.clip(0.5 + x[k] / 0.095, 0, 1))
                    mix = (left, 1 - left, 0.0) if crown[k] else (0.0, 0.0, 1.0)
                    for index, amount in enumerate(mix, len(bones)):
                        influences[index] = influences.get(index, 0.0) + amount * share
            slots = sorted(influences.items(), key=lambda i: -i[1])[:4]
            ids[k] = 0
            weights[k] = 0
            for i, (joint, amount) in enumerate(slots):
                ids[k, i] = joint
                weights[k, i] = amount
            weights[k] /= weights[k].sum()
        assert np.allclose(weights.sum(1), 1, atol=0.001)
    values = np.concatenate((matrices, controls)).astype("<f4")
    inv.update(count=len(joints), bufferView=len(doc["bufferViews"]))
    doc["bufferViews"].append(
        {"buffer": 0, "byteOffset": len(data), "byteLength": values.nbytes}
    )
    data = data + values.tobytes()
    doc["buffers"][0]["byteLength"] = len(data)
    return data


def restore_held_blinks(doc, data):
    """The pinned donor flattened constant two-lid poses before reducing keys."""
    for clip in doc["animations"]:
        for channel in clip["channels"]:
            target = channel["target"]
            if target["path"] != "weights":
                continue
            sampler = clip["samplers"][channel["sampler"]]
            mesh = doc["meshes"][doc["nodes"][target["node"]]["mesh"]]
            frames = doc["accessors"][sampler["input"]]["count"]
            count = len(mesh["weights"])
            output = doc["accessors"][sampler["output"]]
            if output["count"] == frames * count:
                continue
            if (frames, count, output["count"]) != (1, 2, 1) or clip["name"] not in (
                "Sleep curled",
                "Fatigue",
            ):
                raise ValueError(f"Unexpected morph key count in {clip['name']}")
            view = doc["bufferViews"][output["bufferView"]]
            pair = arr(doc, data, sampler["output"]).tobytes() * count
            view.update(byteOffset=len(data), byteLength=len(pair))
            output["count"] = count
            data.extend(pair)
    doc["buffers"][0]["byteLength"] = len(data)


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
        restore_held_blinks(doc, blob)
        blob = fit(doc, blob, donor, base)
        blob = rig_groom(doc, blob)
        blob = layer_locks(doc, blob)
        # Repack once after extending the groom. Leave no obsolete vertex
        # or inverse-bind data in the runtime file.
        packed = bytearray()
        for view in doc["bufferViews"]:
            offset = view.get("byteOffset", 0)
            packed.extend(bytes(-len(packed) % 4))
            view["byteOffset"] = len(packed)
            packed.extend(blob[offset : offset + view["byteLength"]])
        packed.extend(bytes(-len(packed) % 4))
        blob = packed
        doc["buffers"][0]["byteLength"] = len(blob)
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

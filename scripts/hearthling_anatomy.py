"""Rest-space contour and skin-weight corrections for the fitted spring-fur rig."""

import numpy as np
from scipy.sparse import coo_matrix, diags


def smooth(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def face_vectors(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def preserve_winding(rest, points, faces, mask):
    # Thin wedges at atlas seams can fold under relaxation. Project each
    # affected triangle back to positive signed area along its area gradient.
    reference = face_vectors(rest, faces)
    axis = unit(reference)
    area = np.linalg.norm(reference, axis=1)
    for _ in range(24):
        projected = (axis * face_vectors(points, faces)).sum(1)
        narrow = projected < 0.05 * area
        if not narrow.any():
            return
        tri = faces[narrow]
        corners = points[tri]
        edges = np.roll(corners, -1, axis=1) - np.roll(corners, 1, axis=1)
        grad = np.cross(edges, axis[narrow, None]) * (mask[tri, None] > 0)
        correction = (0.15 * area[narrow] - projected[narrow]) / (grad**2).sum((1, 2))
        np.add.at(points, tri, grad * correction[:, None, None])
    raise ValueError("Folded triangle in Hearthling fit")


def sculpt(doc, data, arr):
    mesh = doc["meshes"][0]["primitives"][0]
    attrs = mesh["attributes"]
    vertices = arr(doc, data, attrs["POSITION"])
    joints = arr(doc, data, attrs["JOINTS_0"])
    weights = arr(doc, data, attrs["WEIGHTS_0"])
    normal = arr(doc, data, attrs["NORMAL"])
    bones = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]

    # Work on shared geometric vertices across UV seams. Leave the split
    # corners, atlas, fur controls, eyes, mouth and individual digits intact.
    _, index, weld = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    weld = weld.ravel()
    faces = weld[arr(doc, data, mesh["indices"]).reshape(-1, 3)]
    p = vertices[index].astype(float)
    skin = np.zeros((len(p), len(bones)))
    np.add.at(skin, (np.arange(len(p))[:, None], joints[index]), weights[index])
    primary = np.array(bones)[skin.argmax(1)]
    x, y, z = p.T.copy()
    lateral = abs(x)
    side = np.sign(x)
    arm = np.char.startswith(primary, "UpperArm") | np.char.startswith(
        primary, "Forearm"
    )
    leg = np.char.startswith(primary, "Thigh") | np.char.startswith(primary, "Shin")
    torso = np.isin(primary, ["Pelvis", "Spine", "Chest", "Neck"])
    # The outer pelt and the facial surface share the Head joint. Shape
    # the back of the pelt as one piece even where the mantle takes over.
    zones = arr(doc, data, attrs["TEXCOORD_1"])[index]
    coat = zones[:, 0] <= -2
    cap = arm * smooth((y - 0.424) / 0.116)
    nape = torso * smooth((y - 0.415) / 0.153)
    # Carry the deltoid up and in across the clavicle. Fill the hollow
    # behind the neck, letting it broaden toward the back of the skull.
    p[:, 0] += x * 0.33 * nape - side * 0.032 * cap
    p[:, 1] += 0.017 * cap + 0.012 * nape
    p[:, 2] += (z - 0.015) * (0.39 * nape + 0.27 * cap) - 0.016 * nape
    occiput = coat * smooth((0.05 - z) / 0.12) * smooth((0.82 - y) / 0.10)
    occiput *= smooth((y - 0.49) / 0.085)
    # Round the flat underside into the nape, tucking the low rear ledge
    # inward and letting the deepest part of the skull sit higher.
    roll = smooth((0.685 - y) / 0.122)
    p[:, 2] += occiput * (0.052 * roll - 0.017)
    p[:, 1] += occiput * roll * (0.043 * smooth((-z - 0.09) / 0.08) - 0.020)
    # Reduced meshes store the corneas on the Head bone in the skin atlas.
    face = (primary == "Head") & ~coat & (zones[:, 1] >= -3)
    cheek = face * smooth((0.116 - z) / 0.082)
    cheek *= np.exp(-(((y - 0.627) / 0.070) ** 2))
    p[:, 2] += (z - 0.018) * 0.085 * cheek
    p[:, 1] -= 0.012 * cheek * smooth((0.675 - y) / 0.11)
    # Round the outside of the upper arm and taper toward the wrist.
    # Shape the haunch around the femur, leaving heel and toe pads untouched.
    upper = arm * smooth((y - 0.35) / 0.07) * smooth((0.545 - y) / 0.05)
    p[:, 0] += side * 0.017 * upper * smooth((lateral - 0.12) / 0.055)
    p[:, 2] += (z - 0.035) * 0.13 * upper
    haunch = (
        (leg | torso)
        * smooth((lateral - 0.063) / 0.075)
        * np.exp(-(((y - 0.215) / 0.088) ** 2))
    )
    haunch *= smooth((y - 0.078) / 0.055)
    p[:, 0] += side * 0.018 * haunch
    p[:, 2] += (z - 0.014) * 0.055 * haunch

    # Make the shoulder and chest follow the same moving surface through
    # the overlap. On reduced skeletons the clavicle is folded into Chest.
    shoulder = (
        (arm | torso) * smooth((y - 0.426) / 0.092) * smooth((lateral - 0.04) / 0.05)
    )
    for sign, suffix in ((1, ".L"), (-1, ".R")):
        area = shoulder * (side == sign)
        influence = smooth((lateral - 0.082) / 0.098)
        skin *= 1 - area[:, None]
        collar = "Clavicle" + suffix
        skin[:, bones.index("UpperArm" + suffix)] += area * influence
        skin[:, bones.index(collar if collar in bones else "Chest")] += area * (
            1 - influence
        )

    # Relax faceting and abrupt weight changes along the actual surface.
    # Spatial nearest-neighbour blur would weld paw to belly on this pose.
    i, j = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    edges = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(p), len(p))).tocsr()
    edges = edges + edges.T
    graph = diags(1 / np.maximum(1, edges.sum(1).A1)) @ edges
    mask = np.maximum.reduce(
        [
            arm * smooth((y - 0.314) / 0.068),
            (leg | torso) * smooth((y - 0.075) / 0.05),
            cheek,
            occiput,
        ]
    )
    # Fewer iterations on the sparse distance meshes keep the same volume.
    for _ in range(3 if "TANGENT" in attrs else 1):
        p += 0.32 * mask[:, None] * (graph @ p - p)
        skin += 0.48 * mask[:, None] * (graph @ skin - skin)
    preserve_winding(vertices[index].astype(float), p, faces, mask)
    slots = np.argsort(-skin, axis=1)[:, :4]
    blend = np.take_along_axis(skin, slots, axis=1)
    blend /= blend.sum(1, keepdims=True)
    active = mask[weld] > 0
    vertices[active] = p[weld[active]]
    joints[active] = slots[weld[active]]
    weights[active] = blend[weld[active]]
    face_n = face_vectors(p, faces)
    n = np.zeros_like(p)
    for corner in faces.T:
        np.add.at(n, corner, face_n)
    n = unit(n)
    for _ in range(2):
        n = unit(n + graph @ n)
    # Share the sloping shoulder normal where the two UV shells meet.
    slope = unit(np.column_stack((x * 3.4, (y - 0.461) * 11, (z - 0.018) * 17)))
    facing = smooth(((n * slope).sum(1) + 0.1) / 0.5)
    mix = (shoulder * smooth((0.19 - lateral) / 0.07) * facing)[:, None]
    n = unit(n * (1 - mix) + slope * mix)
    alpha = mask[weld, None]
    normal[active] = unit(normal * (1 - alpha) + n[weld] * alpha)[active]
    if "TANGENT" in attrs:
        tangent = arr(doc, data, attrs["TANGENT"])[:, :3]
        tangent[active] = unit(
            tangent - normal * (normal * tangent).sum(1, keepdims=True)
        )[active]
    doc["accessors"][attrs["POSITION"]].update(
        min=vertices.min(0).tolist(), max=vertices.max(0).tolist()
    )

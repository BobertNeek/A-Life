"""Fire an articulated Shaper's hand from the editable five-pose Blender master.

blender -b --factory-startup -P scripts/build_shaper_hand.py -- --review
The original rig stays editable. The complete dressed scene goes in target/shaper-hand.
"""
import base64
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


ROOT = Path(__file__).resolve().parents[1]
HAND = ROOT / "crates/alife_game_app/assets/hand"
OUT = ROOT / "target/shaper-hand"
OUT.mkdir(exist_ok=True, parents=True)
GLB = HAND / "wizard-god-hand.glb"
CARRY_RADIUS = .30
TAU = 2 * math.pi
RNG = random.Random(326)

bpy.ops.wm.open_mainfile(filepath=str(HAND / "wizard-god-hand.blend"))
scene = bpy.context.scene
rig = bpy.data.objects["WizardHand_Rig"]
body = bpy.data.objects["WizardHand_Skin"]
extras = bpy.data.collections.new("Shaper | Wheel-thrown cuff")
scene.collection.children.link(extras)


def rgb(hexcode):
    return tuple(((int(hexcode[i:i+2], 16) / 255 + .055) / 1.055) ** 2.4 for i in (0, 2, 4))


def material(name, tone, roughness, metal=0.0, vertex_color=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*rgb(tone), 1.)
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = m.diffuse_color
    bs.inputs["Roughness"].default_value = roughness
    bs.inputs["Metallic"].default_value = metal
    if vertex_color:
        attr = m.node_tree.nodes.new("ShaderNodeVertexColor")
        attr.layer_name = "ArtColor"
        m.node_tree.links.new(attr.outputs[0], bs.inputs["Base Color"])
    return m


slip = material("Kiln red | burnished slip", "c36943", .71, vertex_color=True)
nails = material("Apricot slip", "d47e59", .54, vertex_color=True)
oxide = material("Manganese glaze", "38232c", .31, .08)
soot = material("Black clay | inside", "211723", .76)
ochre = material("Old gold | line inlay", "dca352", .34, .56)
edge = material("Bronze | fired rim", "96512e", .39, .4)
jade = material("Celadon seal", "57b6a4", .22, .08)


def remould():
    # Put the saddle joint low in the palm. The metacarpal travels obliquely
    # toward the palm side, rather than rotating like a fifth parallel digit.
    thumb = [(.178, -.043, .46), (.525, -.145, .832), (.78, -.17, 1.116), (.971, -.217, 1.36)]
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for i in range(3):
        bone = rig.data.edit_bones[f"Thumb_{i}"]
        bone.head, bone.tail = thumb[i], thumb[i+1]
        bone.align_roll(Vector((0, 1, 0)))
    bpy.ops.object.mode_set(mode="OBJECT")
    chains = {}
    for name in ("Index", "Middle", "Ring", "Little", "Thumb"):
        bones = [rig.data.bones[f"{name}_{i}"] for i in range(3)]
        chains[name] = [b.head_local[:] for b in bones] + [bones[-1].tail_local[:]]
    (OUT / "skeleton.json").write_text(json.dumps(chains))
    subprocess.run(["python", str(ROOT / "scripts/sculpt_shaper_palm.py"), str(OUT)], check=True)
    mesh = bpy.data.meshes.new("Clay | continuous palm and web")
    with np.load(OUT / "sculpt.npz") as volume:
        mesh.from_pydata(volume["verts"].tolist(), [], volume["faces"].tolist())
    bm = bmesh.new()
    bm.from_mesh(mesh)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    body.vertex_groups.clear()
    body.data = mesh
    mesh.materials.append(slip)
    for face in mesh.polygons:
        face.use_smooth = True
    mesh.update()
    return chains


def bind(chains):
    # Smoothly share the web between palm, metacarpal and proximal phalanx.
    # Use arc distance along the chain, so the same blend crosses each joint.
    def ease(t):
        t = min(1., max(0., t))
        return t * t * (3. - 2. * t)
    groups = {b.name: body.vertex_groups.new(name=b.name) for b in rig.data.bones}
    chains = {n: list(map(Vector, pts)) for n, pts in chains.items()}
    weights = np.zeros((len(body.data.vertices), len(groups)), dtype="f")
    for v in body.data.vertices:
        p = v.co
        choices = []
        for name, pts in chains.items():
            if name != "Thumb" and p.z < pts[0].z - .23:
                continue
            if name == "Thumb" and (p.x < .09 or p.z > 1.55):
                continue
            for j, (a, b) in enumerate(zip(pts, pts[1:])):
                ab = b - a
                t = min(1., max(0., (p-a).dot(ab) / ab.length_squared))
                choices.append(((p - a - t * ab).length, name, j + t))
        _, name, along = min(choices, default=(0, "Index", 0))
        if name == "Thumb":
            strength = ease((p.x - .11) / .47) * ease((p.z - .34) / .35)
            strength *= 1. - .7 * ease((p.z-.94)/.29) * (1. - ease((p.x-.41)/.33))
            band = .37
        else:
            strength = ease((p.z - chains[name][0].z + .2) / .38)
            band = .28
        weights[v.index, groups["HandRoot"].index] = 1. - strength
        a = ease((along - 1. + band)/(2.*band))
        b = ease((along - 2. + band)/(2.*band))
        for i, w in enumerate((1.-a, a-b, b)):
            weights[v.index, groups[f"{name}_{i}"].index] = w * strength
    # Diffuse on the actual skin, not Euclidean distance. Adjacent fingers
    # can touch without borrowing weights, and the thumb web never tears.
    edges = np.array([e.vertices[:] for e in body.data.edges])
    a, b = np.concatenate([edges, edges[:, ::-1]]).T
    adj = np.bincount(a)[:, None]
    # A broader falloff at the heel keeps the opposing thumb from pinching
    # a fold into the wrist. Keep the tight bindings at the fingertip pads.
    heel = np.array([ease((v.co.x - .04) / .24) * ease((.93 - v.co.z) / .27)
                     for v in body.data.vertices], dtype="f")[:, None]
    for step in range(45):
        accum = np.zeros_like(weights)
        np.add.at(accum, a, weights[b])
        weights += (.72 if step < 13 else .72 * heel) * (accum / adj - weights)
    # Decimation leaves irregularly spaced vertices. Smooth by physical
    # distance as well as edge count to remove individual weight spikes.
    tree = KDTree(len(weights))
    for v in body.data.vertices:
        tree.insert(v.co, v.index)
    tree.balance()
    before = weights.copy()
    for v in body.data.vertices:
        x, y, z = v.co
        if z < 1.24:
            amount = ease((x - .04) / .18) * ease((1.20 - z) / .26)
            radius = .168
        else:
            amount = ease((z - 1.44) / .27) * ease((2.315 - z) / .12)
            radius = .086
        if not amount:
            continue
        nearby = [(idx, (1. - (dist / radius) ** 2) ** 3)
                  for _, idx, dist in tree.find_range(v.co, radius)
                  if v.normal.dot(body.data.vertices[idx].normal) > .48]
        if not nearby:
            continue
        ids, factors = zip(*nearby)
        average = np.average(before[list(ids)], axis=0, weights=factors)
        weights[v.index] += amount * (average - weights[v.index])
    # Diffusion across the short last joint pulls the nail back when the
    # finger curls. Keep the pad together and blend only at the knuckle.
    for name, pts in chains.items():
        group = groups[name + "_2"].index
        axis = pts[3] - pts[2]
        for i in np.flatnonzero(weights[:, group] > .2):
            along = (body.data.vertices[int(i)].co - pts[2]).dot(axis) / axis.length_squared
            lock = ease((along - .03) / .36)
            weights[i] *= 1. - lock
            weights[i, group] += lock
    for i, row in enumerate(weights):
        active = [j for j in np.argsort(-row)[:4] if row[j] > .0008]
        total = sum(row[j] for j in active)
        for j in active:
            body.vertex_groups[int(j)].add([i], row[j] / total, "REPLACE")


def sculpt():
    chains = remould()
    tone = rgb("c3653e")
    for v in body.data.vertices:
        x, y, z = v.co
        if y > 0 and abs(x) < .5:
            # Dorsal ridges run from the wrist into the four knuckles.
            knuckles = max(math.exp(-((x - k * (.4 + .48 * z)) / .08)**2)
                           for k in (.34, .11, -.14, -.34))
            v.co.y += (knuckles - .28) * .029 * math.exp(-((z - 1.03) / .36) ** 2)
    body.data.update()
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    for kind, name in [("SMOOTH", "Polish"), ("DECIMATE", "Gameplay mesh")]:
        modifier = body.modifiers.new(name, kind)
        if kind == "SMOOTH":
            modifier.factor = .64
            modifier.iterations = 5
        else:
            modifier.ratio = min(1., 17400 / sum(len(f.vertices) - 2 for f in body.data.polygons))
        bpy.ops.object.modifier_move_to_index(modifier=name, index=0)
        bpy.ops.object.modifier_apply(modifier=name)
    bind(chains)
    colors = body.data.color_attributes.new(name="ArtColor", type="BYTE_COLOR", domain="POINT")
    for i, col in enumerate(colors.data):
        idx = i if colors.domain == "POINT" else body.data.loops[i].vertex_index
        v = body.data.vertices[idx]
        x, y, z = v.co
        wear = .12 * max(v.normal.y, .0) + .11 * max(z - 1.4, .0)
        firing = .9 + .095 * math.sin(11 * z + 6 * x) * math.sin(9 * x - 17 * y)
        fleck = RNG.uniform(-.032, .048) - (.14 if RNG.random() < .023 else 0)
        joint = min(1., 2.0 * (1. - max((g.weight for g in v.groups), default=1.)))
        shade = max(.45, firing + wear + fleck - .16 * joint - .19 * max(0, .55 - z) * 2.)
        col.color = (*[v * shade for v in tone], 1.)
    surface = BVHTree.FromPolygons([v.co for v in body.data.vertices],
                                   [p.vertices[:] for p in body.data.polygons])
    for o in scene.objects:
        if o.name.startswith("WizardHand_Nail_"):
            name = o.name.split("_")[-1]
            bone = rig.data.bones[name + "_2"]
            axis = (bone.tail_local - bone.head_local).normalized()
            width = Vector((axis.z, 0., -axis.x)).normalized()
            normal = axis.cross(width).normalized()
            # Trim the nail well behind the pad. The rounded rectangle follows
            # the nail bed, with a soft cuticle and an almost flush outer edge.
            radius = bone.length * .37
            count, rings = 28, 7
            verts, faces, skin, tints = [], [], [], []
            tone = rgb("d88361")
            for row in range(rings + 1):
                r = row / rings
                for col in range(count if row else 1):
                    a, b = math.cos(TAU * col / count), math.sin(TAU * col / count)
                    size = r / (abs(a)**3 + abs(b)**3)**(1 / 3)
                    a, b = a * size, b * size
                    p = bone.tail_local - axis * radius * (1.28 - b * .69 - .065 * a*a)
                    p += width * radius * (.605 * a * (1. + .04 * b))
                    hit, _, face, _ = surface.ray_cast(p + normal * .25, -normal, .5)
                    assert hit is not None, name
                    verts.append(hit + normal * radius * (.027 - .044 * r**10))
                    # Burnish the free edge and shade the cuticle in the
                    # slip itself, without adding a raised rim to the mesh.
                    edge = max(0., (b + .23 * a*a - .68) / .32)
                    shade = 1. - .48 * r**7 + .72 * edge
                    tints.append((*[c * shade for c in tone], 1.))
                    tri = [body.data.vertices[k] for k in body.data.polygons[face].vertices]
                    abc = [v.co for v in tri]
                    w = [((abc[i-2] - hit).cross(abc[i-1] - hit)).length for i in range(3)]
                    blend = {}
                    for v, weight in zip(tri, w):
                        for g in v.groups:
                            key = body.vertex_groups[g.group].name
                            blend[key] = blend.get(key, 0) + weight * g.weight / sum(w)
                    skin.append(blend)
                    if row:
                        i = 1 + (row - 1) * count + col
                        j = 1 + (row - 1) * count + (col+1) % count
                        faces.append((0, j, i) if row == 1 else (i-count, j-count, j, i))
            o.vertex_groups.clear()
            o.data = bpy.data.meshes.new(name + " | slip")
            o.data.from_pydata(verts, [], faces)
            o.data.materials.append(nails)
            color = o.data.color_attributes.new(name="ArtColor", type="BYTE_COLOR", domain="POINT")
            for item, tint in zip(color.data, tints):
                item.color = tint
            for face in o.data.polygons:
                face.use_smooth = True
            for i, blend in enumerate(skin):
                for label, weight in blend.items():
                    group = o.vertex_groups.get(label) or o.vertex_groups.new(name=label)
                    group.add([i], weight, "REPLACE")
            o.data.update()


def piece(name, vertices, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    for face in mesh.polygons:
        face.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    extras.objects.link(obj)
    obj.parent = rig
    group = obj.vertex_groups.new(name="HandRoot")
    group.add(list(range(len(vertices))), 1., "REPLACE")
    obj.modifiers.new(name="Wrist", type="ARMATURE").object = rig
    return obj


def turned(name, profile, mat, n=64):
    # A closed cross section preserves the hollow back and the slight flare
    # of the thrown profile from every camera angle.
    pts, faces = [], []
    for j, (z, rx, ry) in enumerate(profile):
        for i in range(n):
            a = TAU * i / n
            pts.append((rx * math.cos(a), .026 + ry * math.sin(a), z))
            k, m = j * n, ((j + 1) % len(profile)) * n
            faces.append((k + i, k + (i + 1) % n, m + (i + 1) % n, m + i))
    return piece(name, pts, faces, mat)


def wire(name, z, rx, ry, r, mat):
    turned(name, [(z + r * math.sin(k * TAU / 10),
                   rx + r * math.cos(k * TAU / 10), ry + r * math.cos(k * TAU / 10))
                  for k in range(10)], mat)


def cabochon(name, x, y, z, rx, ry, rz, mat):
    pts, faces, n, rows = [], [], 32, 12
    for j in range(rows + 1):
        p = math.pi * (j / rows - .5)
        for k in range(n):
            a = TAU * k / n
            pts.append((x + rx * math.cos(p) * math.cos(a),
                        y + ry * math.cos(p) * math.sin(a), z + rz * math.sin(p)))
            if j < rows:
                i, q = j * n + k, j * n + (k + 1) % n
                faces.append((i, q, q + n, i + n))
    piece(name, pts, faces, mat)


def cuff():
    turned("Glazed sleeve", [
        (-.18, .41, .302), (-.172, .439, .32), (-.155, .445, .325),
        (-.122, .445, .326), (-.08, .435, .318), (.015, .426, .298),
        (.11, .425, .285), (.17, .429, .28), (.195, .437, .286),
        (.248, .443, .277), (.272, .436, .269), (.29, .419, .251),
        (.30, .368, .171), (.28, .312, .132), (.23, .29, .12),
        (.085, .31, .16), (-.095, .355, .225), (-.163, .366, .254),
        (-.18, .38, .268)
    ], oxide)
    turned("Fired well", [(-.155, .361, .25), (.186, .334, .20), (.186, .30, .17),
                          (-.075, .301, .17), (-.16, .349, .244)], soot)
    cabochon("Cuff interior", 0, .026, -.042, .355, .216, .047, soot)
    wire("Heel of the cuff", -.149, .442, .324, .012, edge)
    wire("Gold thread", -.108, .441, .323, .008, ochre)
    wire("Engraved edge", .125, .425, .283, .013, edge)
    turned("Gilded lip", [(.147, .429, .282), (.154, .441, .294), (.168, .445, .296),
                           (.222, .451, .293), (.236, .448, .287), (.241, .439, .275),
                           (.20, .421, .261), (.163, .421, .266)], ochre)
    wire("Hairline of the lip", .231, .446, .285, .008, edge)
    cabochon("Setting", 0, .326, .046, .145, .05, .144, edge)
    cabochon("Bezel", 0, .342, .046, .126, .05, .126, ochre)
    cabochon("Inner bezel", 0, .361, .046, .104, .04, .104, soot)
    cabochon("Celadon seal", 0, .38, .046, .094, .058, .094, jade)


def precision_grip(carry):
    """Bend toward both sides of a shared contact, in the rig's glTF axes."""
    def local(p):
        return Vector((p.x, -p.z, p.y))

    def direction(degrees, lateral):
        a = math.radians(degrees)
        return Vector((lateral, math.cos(a), math.sin(a))).normalized()

    # The skin extends past the joint tails. Leave room for the two rounded
    # pads to kiss in Grab, or to surround a 0.30-radius sphere in Carry.
    center = Vector((.477, 1.354, .775) if carry else (.412, 1.386, .716))
    half_span = .318 if carry else .012
    index = direction(119 if carry else 137, .045)
    thumb = direction(32 if carry else 24, -.08)
    axis = (thumb - index).normalized()
    for digit, sign, pad, pole, twist in [
        ("Index", 1., index, Vector((.32, 1., -.20)), .05),
        ("Thumb", -1., thumb, Vector((1., -.34, .55)), -1.47),
    ]:
        bones = [rig.pose.bones[f"{digit}_{i}"] for i in range(3)]
        a, b, c = (bone.bone.length for bone in bones)
        base = bones[0].bone.head_local
        root = Vector((base.x, base.z, -base.y))
        tip = center + sign * half_span * axis
        # Fix the last phalanx's approach to the contact first. The remaining
        # two segments form a triangle. The pole picks the natural bend plane.
        distal = tip - c * pad
        chord = distal - root
        d = chord.length
        assert abs(a - b) < d < a + b
        along = (d * d + a * a - b * b) / (2 * d)
        up = chord.normalized()
        out = (pole - up * pole.dot(up)).normalized()
        knuckle = root + along * up + math.sqrt(a * a - along * along) * out
        pose = [local(p) for p in (root, knuckle, distal, tip)]
        for i, bone in enumerate(bones):
            aim = (pose[i+1] - pose[i]).normalized()
            rest = bone.bone.matrix_local.to_quaternion()
            swing = (rest @ Vector((0, 1, 0))).rotation_difference(aim)
            roll = Matrix.Rotation(twist * (.16, .77, 1.)[i], 4, aim)
            bone.matrix = Matrix.Translation(pose[i]) @ roll @ (swing @ rest).to_matrix().to_4x4()
            bpy.context.view_layer.update()

    for i, (digit, curl) in enumerate([
        ("Middle", (83, 91, 54)), ("Ring", (85, 90, 57)), ("Little", (85, 88, 57))
    ]):
        for j, degrees in enumerate(curl):
            bone = rig.pose.bones[f"{digit}_{j}"]
            bone.rotation_euler = (math.radians(degrees) * (.891 if carry else .973),
                                   0., (.062 - i * .019) if j == 0 else 0.)


def oppose(name):
    if name in ("Carry", "Grab"):
        precision_grip(name == "Carry")
        return
    # Metacarpal abduction first, then flex at the two visible joints.
    bones = [rig.pose.bones[f"Thumb_{i}"] for i in range(3)]
    rest = [b.bone.head_local.copy() for b in bones] + [bones[-1].bone.tail_local.copy()]
    lens = [(b - a).length for a, b in zip(rest, rest[1:])]
    if name == "Point":
        # Leave the nail and the last phalanx clear of the thenar pad from
        # the oblique island view. Only close against the index on pickup.
        aim = (.785, -.54, 1.35)
        bend = (.542, -.198, .798), (.746, -.398, 1.08)
        twist = .44
    else:
        aim = (.914, -.451, 1.295) if name == "Hover" else (.966, -.355, 1.302)
        bend = (.54, -.15, .796), (.81, -.266, 1.04)
        twist = .33
    chain = [rest[0]] + [Vector(p) for p in (*bend, aim)]
    for _ in range(36):
        chain[3] = Vector(aim)
        for i in (2, 1, 0):
            chain[i] = chain[i+1] + (chain[i] - chain[i+1]).normalized() * lens[i]
        chain[0] = rest[0]
        for i in range(3):
            chain[i+1] = chain[i] + (chain[i+1] - chain[i]).normalized() * lens[i]
    for i, bone in enumerate(bones):
        axis = (chain[i+1]-chain[i]).normalized()
        swing = (rest[i+1]-rest[i]).normalized().rotation_difference(axis)
        rot = swing @ bone.bone.matrix_local.to_quaternion()
        roll = Matrix.Rotation(-twist * (.4, .82, 1.)[i], 4, axis)
        bone.matrix = Matrix.Translation(chain[i]) @ roll @ rot.to_matrix().to_4x4()
        bpy.context.view_layer.update()


def animate():
    # Keep the two contact bones fixed. The other fingers settle in
    # a staggered wave and recoil a little on each breath.
    for name, duration, amplitude in (("Hover", 84, .069), ("Point", 68, .041),
                                      ("Carry", 73, .026), ("Grab", 58, .037), ("Release", 20, .05)):
        action = bpy.data.actions[name]
        rig.animation_data.action = action
        scene.frame_set(1)
        oppose(name)
        rest = {b.name: b.rotation_euler.copy() for b in rig.pose.bones}
        for f in action.fcurves if hasattr(action, "fcurves") else action.layers[0].strips[0].channelbags[0].fcurves:
            while len(f.keyframe_points) > 1:
                f.keyframe_points.remove(f.keyframe_points[-1])
        for frame in sorted(set([1 + round(i * duration / 8) for i in range(9)])):
            phase = (frame - 1) * TAU / duration
            for i, digit in enumerate(("Index", "Middle", "Ring", "Little", "Thumb")):
                fixed = digit == "Index" or digit == "Thumb" and name in ("Grab", "Carry")
                wave = math.sin(phase + .55 * i) - math.sin(.55 * i)
                curl = amplitude * wave if not fixed else 0.
                for j in range(3):
                    b = rig.pose.bones[f"{digit}_{j}"]
                    if digit == "Thumb":
                        b.location = (0., 0., 0.)
                        b.keyframe_insert(data_path="location", frame=frame)
                    b.rotation_euler = rest[b.name]
                    b.rotation_euler.x += curl * (.62, .77, .49)[j]
                    if name == "Hover" and not fixed and digit != "Thumb":
                        b.rotation_euler.x += (.0, .085, .13, .15, .12)[i] * (1., .95, .57)[j]
                        if j == 0:
                            b.rotation_euler.z += (0., .05, .075, .14, .045)[i]
                    if not fixed and j == 0:
                        b.rotation_euler.z += .018 * wave
                    b.keyframe_insert(data_path="rotation_euler", frame=frame)
        action.use_frame_range = True
        action.frame_start, action.frame_end = 1, duration + 1
        rig.animation_data.action = None
    scene.frame_end = 85
    scene.frame_set(1)


def verify_fingertips(name):
    """The width and depth must taper even after the joints bend."""
    deps = bpy.context.evaluated_depsgraph_get()
    surface = BVHTree.FromObject(body, deps)
    for digit in ("Index", "Middle", "Ring", "Little", "Thumb"):
        bone = rig.pose.bones[digit + "_2"]
        for direction in (bone.x_axis, bone.z_axis):
            last = math.inf
            for t in (.35, .54, .70, .86):
                origin = bone.head.lerp(bone.tail, t)
                distances = [surface.ray_cast(origin, sign * direction)[3] for sign in (-1., 1.)]
                assert None not in distances, f"{name}: open {digit} pad"
                diameter = sum(distances)
                assert diameter < last, f"{name}: {digit} widens toward the fingertip at {t}"
                last = diameter
        nail = bpy.data.objects["WizardHand_Nail_" + digit].evaluated_get(deps)
        lift = max(surface.find_nearest(v.co)[3] for v in nail.data.vertices)
        assert lift < .02 * bone.length, f"{name}: raised {digit} nail"


def verify_grip(name, center):
    """Measure the posed skin. A bone-end distance alone misses a folded pad."""
    skin = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    points = [v.co.copy() for v in skin.vertices]

    def pad(digit):
        group = body.vertex_groups[digit + "_2"].index
        ids = {v.index for v in body.data.vertices
               if any(g.group == group and g.weight > .78 for g in v.groups)}
        faces = [f.vertices[:] for f in skin.polygons if ids.issuperset(f.vertices)]
        return BVHTree.FromPolygons(points, faces), [points[i] for i in ids]

    index, a = pad("Index")
    thumb, b = pad("Thumb")
    if name == "Grab":
        assert index.overlap(thumb), "Pinch did not close"
        for surface, samples in [(index, b), (thumb, a)]:
            for sample in samples:
                p, n, _, distance = surface.find_nearest(sample)
                if distance < .04 and (sample - p).dot(n) < 0:
                    assert distance < .006 and (p - center).length < .078, "Pinch crossed a finger"
    else:
        assert not index.overlap(thumb)
        assert min((p - center).length for p in points) > .285, "Finger inside the ball"
        for samples in (a, b):
            assert min((p - center).length for p in samples) < .303, "Finger away from the ball"


def export():
    data = json.loads((HAND / "hand-specification.json").read_text())
    mesh = body.data
    data["skin_triangles"] = sum(len(f.vertices)-2 for f in mesh.polygons)
    data["overall_length_m"] = round(max(v.co.z for v in mesh.vertices) - min(v.co.z for v in mesh.vertices), 6)
    data["fingers_m"]["Thumb_MCP_to_tip"] = round(sum(rig.data.bones[f"Thumb_{i}"].length for i in (1, 2)), 6)
    for name, entry in data["pose_contacts"].items():
        rig.animation_data.action = bpy.data.actions[name]
        scene.frame_set(1)
        verify_fingertips(name)
        tip = rig.pose.bones["Index_2"].tail
        grip = name in ("Carry", "Grab")
        other = rig.pose.bones["Thumb_2"].tail if grip else tip
        mid = (tip + other) / 2.
        if grip:
            verify_grip(name, mid)
        entry["glTF_model_contact_xyz"] = [round(v, 6) for v in (mid.x, mid.z, -mid.y)]
        entry["pinch_gap_m"] = round((tip-other).length, 6) if grip else None
    data.pop("approved_revision", None)
    data["source"] = "scripts/build_shaper_hand.py"
    (HAND / "hand-specification.json").write_text(json.dumps(data, indent=2)+"\n", newline="\n")
    rig.animation_data.action = bpy.data.actions["Hover"]
    scene.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    for o in scene.objects:
        if o.type in ("MESH", "ARMATURE"):
            o.select_set(True)
    bpy.context.view_layer.objects.active = rig
    scene.camera = bpy.data.objects["Hand dorsal"]
    bpy.ops.export_scene.gltf(
        filepath=str(GLB), export_format="GLB", use_selection=True, export_animations=True,
        export_animation_mode="ACTIONS", export_frame_range=False, export_vertex_color="ACTIVE",
        export_cameras=False, export_lights=False, export_morph=False, export_yup=True)
    data = GLB.read_bytes()
    gltf = json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])
    assert sorted(a["name"] for a in gltf["animations"]) == ["Carry", "Grab", "Hover", "Point", "Release"]
    assert len(gltf["skins"][0]["joints"]) == 16
    assert all("skin" in node for node in gltf["nodes"] if "mesh" in node)
    assert any("COLOR_0" in m["primitives"][0]["attributes"] for m in gltf["meshes"])
    print("Exported", len(gltf["meshes"]), "skinned meshes and", len(gltf["animations"]), "actions")


def pose_workspace():
    """Leave the dressed .blend ready for thumb opposition and grip edits."""
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    rig.show_in_front = True
    rig.data.display_type = "STICK"
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="DESELECT")
    for joint in rig.pose.bones:
        if joint.parent:
            joint.lock_location = joint.lock_scale = (True, True, True)
        joint.color.palette = "THEME04" if joint.name.startswith("Thumb_") else "THEME09"
    thumb = rig.pose.bones["Thumb_0"]
    rig.data.bones.active = thumb.bone
    thumb.select = True
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.overlay.show_overlays = True
            space.overlay.show_bones = True
            space.shading.type = "SOLID"
            space.shading.color_type = "MATERIAL"
            view = space.region_3d
            view.view_location = Vector((.15, -.05, 1.09))
            view.view_distance = 3.65
            view.view_perspective = "ORTHO"
            view.view_rotation = Vector((1.5, 5., 1.8)).to_track_quat("Z", "Y")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "shaper-hand.blend"), compress=True)
    bpy.ops.object.mode_set(mode="OBJECT")


def review(prefix):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 8
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 460, 530, 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (.078, .057, .063, 1.)
    for obj in bpy.data.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    target = Vector((.15, -.05, 1.09))
    for pos, energy, size, color in [((3, 3, 5), 390, 3, (1., .87, .75)),
                                     ((-5, 2, 1), 230, 4, (.75, .86, 1.)),
                                     ((-1, -3, 4), 360, 2, (1., .68, .43))]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        light = bpy.context.object
        light.data.energy, light.data.size, light.data.color = energy, size, color
        light.rotation_euler = (target - light.location).to_track_quat("-Z", "Y").to_euler()
    camera = scene.camera = bpy.data.objects["Hand dorsal"]
    camera.data.type, camera.data.ortho_scale = "ORTHO", 3.10
    for i, (name, at) in enumerate((("Hover", (1.85, 5, -.72)), ("Point", (-2.9, 5, 2.1)),
                                    ("Carry", (5., -2., 2.2)), ("Grab", (0., -5, 1.2)))):
        camera.location = at
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        rig.animation_data.action = bpy.data.actions[name]
        scene.frame_set(1 if i == 0 else 17)
        scene.render.filepath = str(OUT / f"{prefix}-{name}.png")
        bpy.ops.render.render(write_still=True)
    if "--blend-review" in sys.argv:
        # Sample local-space quaternion blends, as in the real-time player.
        keys = []
        for name in ("Point", "Carry"):
            rig.animation_data.action = bpy.data.actions[name]
            scene.frame_set(1)
            keys.append([b.matrix_basis.to_quaternion() for b in rig.pose.bones])
        rig.animation_data.action = None
        camera.location = (4.3, 2.9, 2.7)
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        for i in range(5):
            for b, a, c in zip(rig.pose.bones, *keys):
                b.rotation_mode = "QUATERNION"
                b.rotation_quaternion = a.slerp(c, i / 4)
            scene.render.filepath = str(OUT / f"{prefix}-blend-{i}.png")
            bpy.ops.render.render(write_still=True)


def review_grip():
    """Keep paired views registered. Only the ball disappears between renders."""
    camera = scene.camera
    camera.data.type = "ORTHO"
    camera.rotation_mode = "QUATERNION"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 7
    scene.cycles.max_bounces = 2
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 1500, 1000, 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (.041, .021, .024, 1.)
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    for pos, energy, color in [((-5, 5, 9), 2700, (1., .90, .81)), ((7, 1, 6), 1020, (.75, .86, 1.)),
                               ((-4, 4, -5), 1200, (1., .72, .44))]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.size, lamp.data.color = energy, 10, color
        lamp.rotation_euler = (-lamp.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.light_add(type="AREA")
    key = bpy.context.object
    key.data.energy, key.data.size, key.data.color = 208, 3.3, (1., .905, .79)
    rig.animation_data.action = bpy.data.actions["Carry"]
    scene.frame_set(1)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64, radius=CARRY_RADIUS)
    ball = bpy.context.object
    ball.location = (rig.pose.bones["Index_2"].tail + rig.pose.bones["Thumb_2"].tail) * .5
    ball.data.materials.append(material("Test ball | celadon", "287f7b", .38))
    for face in ball.data.polygons:
        face.use_smooth = True

    # The renderer defines the grip axes in Y-up game space.
    focus = Vector((.12, -.25, .82))
    for yaw, pitch, roll, scale, views in [
        (-16, 18, 39, 2.72, [("Carry", True), ("Carry-clear", False)]),
        (11, -47, 28, 3.08, [("Carry-inside", False), ("Carry-inside-ball", True)]),
        (-21, 14, 49, 2.72, [("Pinch", False)]),
    ]:
        a, b, r = map(math.radians, (yaw, pitch, roll))
        eye = Vector((math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), -math.sin(b)))
        right = Vector((0., math.sin(r), -math.cos(r))).cross(eye).normalized()
        view = Matrix([(v.x, -v.z, v.y) for v in (right, eye.cross(right), eye)]).transposed().to_quaternion()
        camera.data.ortho_scale = scale
        camera.rotation_quaternion = view
        camera.location = focus + view @ Vector((0, 0, 8))
        key.location = focus + view @ Vector((-2.4, 3.3, 4))
        key.rotation_euler = (focus - key.location).to_track_quat("-Z", "Y").to_euler()
        for name, visible in views:
            rig.animation_data.action = bpy.data.actions["Grab" if name == "Pinch" else "Carry"]
            scene.frame_set(1)
            ball.hide_render = not visible
            scene.render.filepath = str(OUT / f"{name}.png")
            bpy.ops.render.render(write_still=True)


def write_pose_viewer():
    """Package the actual exported skin, five actions and a non-WebGL fallback."""
    html = Path(__file__).with_name("shaper_hand_review.html").read_text(encoding="utf-8")
    lengths = json.loads((HAND / "hand-specification.json").read_text())["fingers_m"]
    html = html.replace("HAND_LENGTHS", json.dumps(lengths)).replace("BALL_RADIUS", str(CARRY_RADIUS))
    for token, path in [("BASE64_HAND", GLB), ("BASE64_FALLBACK", OUT / "Carry.png")]:
        html = html.replace(token, base64.b64encode(path.read_bytes()).decode("ascii"))
    (OUT / "Pose-review-3D.html").write_text(html, encoding="utf-8", newline="\n")


if "--before" in sys.argv:
    review("base")
elif "--review-grip" in sys.argv:
    # Read the dressed rig without exporting or touching the production asset.
    bpy.ops.wm.open_mainfile(filepath=str(OUT / "shaper-hand.blend"))
    scene = bpy.context.scene
    rig = bpy.data.objects["WizardHand_Rig"]
    bpy.ops.object.mode_set(mode="OBJECT")
    review_grip()
    write_pose_viewer()
else:
    sculpt()
    cuff()
    animate()
    export()
    pose_workspace()
    if "--review" in sys.argv:
        review("kiln")

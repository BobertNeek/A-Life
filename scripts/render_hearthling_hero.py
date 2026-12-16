"""Shipping GLB comparisons in Blender; pass draft, plates, nursery or editable."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
HERE = ROOT / "crates/alife_game_app/assets/creatures/hearthling"
OUT = ROOT / "docs/media/hearthling-v4-review"
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.gettempdir()) / "hearthling-v4-bake"
TMP.mkdir(exist_ok=True)
LIFE = HERE / "life-stages.json"
NAMES = [
    "01_profile_and_muzzle_before_after",
    "02_hearthling_front_and_3q_portrait",
    "03_hearthling_turnaround_v4",
    "04_hearthling_lods_and_ages_v4",
]


def compose():
    from PIL import Image, ImageDraw, ImageFont

    with (
        Image.open(TMP / "front.png") as front,
        Image.open(TMP / "three-quarter.png") as angled,
    ):
        portraits = Image.new("RGB", (front.width + angled.width, front.height))
        portraits.paste(front, (0, 0))
        portraits.paste(angled, (front.width, 0))
        portraits.save(OUT / (NAMES[1] + ".png"))

    panel = Image.new("RGB", (2400, 2080), (243, 238, 224))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("segoeui.ttf", 32)
    for row, (model, caption) in enumerate(
        (("before", "Previous adult · bff91141"), ("hearthling", "Revised adult"))
    ):
        draw.text((24, 1040 * row + 8), caption, fill=(46, 47, 39), font=font)
        for col, view in enumerate(("side", "angled")):
            with Image.open(TMP / f"{model}-{view}.png") as shot:
                panel.paste(shot, (1200 * col, 1040 * row + 60))
    panel.save(OUT / (NAMES[0] + ".png"))

    for i, title, rows in [
        (
            2,
            "Hearthling   /   Sculpt turnaround",
            [("before", "Previous adult · bff91141"), ("after", "Revised adult")],
        ),
        (
            3,
            "Distance and age",
            [
                (
                    "lod",
                    "Hero                              Mid-distance                        Far-distance",
                ),
                (
                    "ages",
                    "Baby                         Child                      Adolescent                      Adult                        Elder",
                ),
            ],
        ),
    ]:
        images = [Image.open(TMP / (key + ".png")).convert("RGB") for key, _ in rows]
        w = images[0].width
        pad = 32
        page = Image.new(
            "RGB",
            (w + 2 * pad, 140 + sum(im.height + 75 for im in images)),
            (243, 238, 224),
        )
        d = ImageDraw.Draw(page)
        d.text(
            (pad, 20),
            title,
            font=ImageFont.truetype("georgia.ttf", 58),
            fill=(46, 47, 39),
        )
        y = 111
        for im, (key, label) in zip(images, rows):
            page.paste(im, (pad, y))
            y += im.height
            if key in ("before", "after"):
                d.text(
                    (pad, y + 9),
                    label,
                    font=ImageFont.truetype("segoeui.ttf", 28),
                    fill=(63, 65, 54),
                )
            else:
                captions = (
                    ["Hero", "Mid-distance", "Far-distance"]
                    if key == "lod"
                    else ["Baby", "Child", "Adolescent", "Adult", "Elder"]
                )
                for j, cap in enumerate(captions):
                    d.text(
                        (pad + w * (j + 0.5) / len(captions), y + 10),
                        cap,
                        font=ImageFont.truetype("segoeui.ttf", 29),
                        fill=(63, 65, 54),
                        anchor="mt",
                    )
            y += 75
        page.save(OUT / (NAMES[i] + ".png"))


if "--compose" in sys.argv:
    compose()
    raise SystemExit

import bpy
import numpy as np
import render_island_props as studio
from mathutils import Matrix, Quaternion, Vector

group = sys.argv[-1]
scene = studio.sc
cam = studio.camera
scene.cycles.samples = 18 if group != "draft" else 9
scene.cycles.transparent_max_bounces = 8
scene.view_settings.look = "AgX - Medium High Contrast"
studio.floor.data.materials[0].use_nodes = True
backing = studio.floor.data.materials[0].node_tree.nodes["Principled BSDF"]
backing.inputs["Base Color"].default_value = (0.113, 0.13, 0.112, 1)
backing.inputs["Roughness"].default_value = 0.94
studio.sun.energy = 1.50
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.37


def area(name, loc, energy, color, size, aim):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = energy
    light.color = color
    light.shape = "DISK"
    light.size = size
    ob = bpy.data.objects.new(name, light)
    scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(aim) - ob.location).to_track_quat("-Z", "Y").to_euler()
    return ob


key = area(
    "Portrait window", (-2.3, -3.0, 3.8), 172, (1.0, 0.905, 0.79), 1.35, (0, 0, 0.65)
)
rim = area("Fur rim", (0.80, 1.65, 2.35), 118, (1, 0.74, 0.44), 1.1, (0, 0, 0.72))
fill = area(
    "Eye reflection", (0.62, -2.0, 1.60), 46, (0.94, 0.96, 1), 0.31, (0, 0, 0.76)
)
cache = {}
life = json.loads(LIFE.read_text())


def snapshot(model, stage="Adult"):
    lookup = (model, stage)
    if lookup in cache:
        return cache[lookup]
    if model == "before":
        old = TMP / "previous"
        (old / "groom").mkdir(parents=True, exist_ok=True)
        path = old / "hearthling.glb"
        for rel in [
            "hearthling.glb",
            *[
                "groom/" + name + ".png"
                for name in (
                    "albedo",
                    "fur-normal",
                    "roughness-ao",
                    "fur-flow",
                    "guard-hairs",
                )
            ],
        ]:
            (old / rel).write_bytes(
                subprocess.check_output(
                    [
                        "git",
                        "show",
                        "bff91141:" + (HERE / rel).relative_to(ROOT).as_posix(),
                    ],
                    cwd=ROOT,
                )
            )
    else:
        path = HERE / (model + ".glb")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    obs = set(bpy.data.objects) - before
    rig = next(o for o in obs if o.type == "ARMATURE")
    rig.animation_data_clear()
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    spec = life["stages"][stage]
    rig.pose.bones["head"].scale = spec["head"]
    rig.pose.bones["spine"].scale = spec.get("spine", [1, 1, 1])
    for name, sign in [("L", 1), ("R", -1)]:
        bone = rig.pose.bones["ear." + name]
        bone.scale = spec["ears"]
        bone.rotation_quaternion = Quaternion(
            (0, 0, 1), sign * math.radians(spec["ear_roll_deg"])
        )
    bpy.context.view_layer.update()
    ob = next(
        o for o in obs if o.type == "MESH" and o.name.startswith("Hearthling_Runtime")
    )
    dep = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(
        ob.evaluated_get(dep), depsgraph=dep, preserve_all_data_layers=True
    )
    mesh.transform(ob.matrix_world)
    mesh.transform(
        Matrix.Scale(
            spec["scale"]
            / (2.071718 if model == "before" else life["source_rest_height_m"]),
            4,
        )
    )
    p = np.array([tuple(v.co) for v in mesh.vertices])
    h = float(np.ptp(p[:, 2]))
    p[:, 2] -= p[:, 2].min()
    mesh.transform(Matrix.Translation((0, 0, -min(v.co.z for v in mesh.vertices))))
    for o in obs:
        bpy.data.objects.remove(o, do_unlink=True)
    cache[lookup] = (mesh, p, h)
    return cache[lookup]


def place(model, stage="Adult", x=0, y=0, z=0, yaw=0):
    mesh, _p, _h = snapshot(model, stage)
    ob = bpy.data.objects.new(stage, mesh)
    scene.collection.objects.link(ob)
    ob.location = (x, y, z)
    ob.rotation_euler.z = yaw
    studio.instances.append(ob)
    return ob


def photo(path, target, eye, span, size):
    studio.shot(target, eye, span, path, *size)


def rows():
    for tag, models, angles in [
        ("before", [("before", "Adult")] * 4, [0, 0.65, np.pi / 2, np.pi]),
        ("after", [("hearthling", "Adult")] * 4, [0, 0.65, np.pi / 2, np.pi]),
        (
            "lod",
            [
                (k, "Adult")
                for k in ("hearthling", "hearthling_lod1", "hearthling_lod2")
            ],
            [0.25] * 3,
        ),
        (
            "ages",
            [
                ("hearthling_elder" if s == "Elder" else "hearthling", s)
                for s in life["stages"]
            ],
            [0.20] * 5,
        ),
    ]:
        studio.clear()
        n = len(models)
        spacing = 1.09 if n < 5 else 0.99
        for j, ((model, stage), angle) in enumerate(zip(models, angles)):
            pos = (j - (n - 1) / 2) * spacing
            ob = place(model, stage, x=pos, yaw=angle)
            pts = snapshot(model, stage)[1]
            xx = pts[:, 0] * np.cos(angle) - pts[:, 1] * np.sin(angle)
            ob.location.x -= 0.5 * (xx.min() + xx.max())
        span = n * spacing
        photo(
            TMP / (tag + ".png"),
            (0, 0, 0.49),
            (0, -1, 0.055),
            span,
            (2580, round(2580 * 1.17 / span)),
        )
    for stage in life["stages"]:
        model = "hearthling_elder" if stage == "Elder" else "hearthling"
        life["stages"][stage]["verified_reference_height_m"] = round(
            snapshot(model, stage)[2], 5
        )
    LIFE.write_text(json.dumps(life, indent=2) + "\n", encoding="utf-8", newline="\n")


if group == "editable":
    studio.clear()
    bpy.ops.import_scene.gltf(filepath=str(HERE / "hearthling.glb"))
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    mesh = max(
        (
            o for o in bpy.context.scene.objects
            if o.type == "MESH" and o.find_armature() == rig
        ),
        key=lambda o: len(o.data.vertices),
    )
    if "Walk" in bpy.data.actions:
        scene.render.fps = 24
        scene.frame_start, scene.frame_end = 0, 27
        rig.animation_data.action = bpy.data.actions["Walk"]
        rig.animation_data.action_slot = rig.animation_data.action.slots[0]
        scene.frame_set(0)
    # Join coplanar triangle pairs within material and UV boundaries in the artist mesh.
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    bmesh.ops.join_triangles(
        bm,
        faces=list(bm.faces),
        cmp_uvs=True,
        cmp_materials=True,
        angle_face_threshold=0.49,
        angle_shape_threshold=0.68,
    )
    bm.to_mesh(mesh.data)
    bm.free()
    mesh.data.update()
    rig.data.display_type = "STICK"
    rig.hide_set(True)
    bpy.context.preferences.filepaths.save_version = 0
    for im in bpy.data.images:
        if (
            im.filepath
            and (HERE / "groom" / Path(bpy.path.abspath(im.filepath)).name).is_file()
        ):
            if im.packed_file:
                im.unpack(method="REMOVE")
            im.filepath = "//groom/" + Path(bpy.path.abspath(im.filepath)).name
    cam.location = (2.1, -6.5, 2.05)
    height = life["source_rest_height_m"]
    cam.rotation_euler = (
        (Vector((0, 0, height / 2)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = height * 1.5
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.wm.save_as_mainfile(
        filepath=str(HERE / "hearthling.blend"), compress=True, relative_remap=False
    )
    # Refresh this editable alone. The runtime meshes have their own fitter.
    manifest = HERE.parents[1] / "production_voxel_v1/production_asset_manifest.json"
    doc = json.loads(manifest.read_bytes())
    editable = HERE / "hearthling.blend"
    entry = next(e for e in doc["entries"] if e["local_path"] == editable.relative_to(ROOT).as_posix())
    digest = 0xCBF29CE484222325
    for byte in editable.read_bytes():
        digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    entry.update(size_bytes=editable.stat().st_size, digest=f"fnv1a64:{digest:016x}")
    entry["generator"].update(date="2026-12-15", tool="Hearthling editable rig and actions")
    manifest.write_bytes((json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode())
elif group in ("draft", "plates", "close", "rows"):
    if group == "draft":
        for tag, yaw in (("side", math.pi / 2), ("angled", 0.63)):
            studio.clear()
            place("hearthling", yaw=yaw)
            photo(
                TMP / ("draft-" + tag + ".png"),
                (0.035, 0, 0.73),
                (0, -1, 0.02),
                0.77,
                (840, 680),
            )
    if group in ("plates", "close"):
        for model in ("before", "hearthling"):
            for tag, yaw in (("side", math.pi / 2), ("angled", 0.64)):
                studio.clear()
                place(model, yaw=yaw)
                photo(
                    TMP / f"{model}-{tag}.png",
                    (0.039, 0, 0.745),
                    (0, -1, 0),
                    0.70,
                    (1200, 980),
                )
        for name, rotation in (("front", 0), ("three-quarter", 0.64)):
            studio.clear()
            place("hearthling", yaw=rotation)
            photo(
                TMP / (name + ".png"),
                (0, -0.02, 0.735),
                (0, -1, 0.04),
                0.70,
                (1360, 1220),
            )
    if group in ("plates", "rows"):
        rows()
elif group == "nursery":
    h = studio.terrain(True)
    x, z = 84.0, 193.0
    c, r = (np.array([x, z]) + 450) * (len(h) - 1) / 900
    i, j = int(c), int(r)
    u, v = c - i, r - j
    y = (
        h[j, i] + (h[j, i + 1] - h[j, i]) * u + (h[j + 1, i + 1] - h[j, i + 1]) * v
        if u >= v
        else h[j, i] + (h[j + 1, i + 1] - h[j + 1, i]) * u + (h[j + 1, i] - h[j, i]) * v
    )
    rows_ = json.loads((studio.A / "props-v2.json").read_text())
    for row in rows_:
        px, py, pz = row["position"]
        if (px - x) ** 2 + (pz - z) ** 2 < 48**2:
            studio.place(
                row["kind"],
                px,
                -pz,
                py,
                row["scale"],
                row["yaw"],
                0,
                row.get("ground_normal"),
            )
    subject = place("hearthling", x=x, y=-z, z=y, yaw=0.38)
    # Blender's preview maps the shipping ear mask into subsurface weight.
    for m in subject.data.materials:
        if "vertex-colored coat" in m.name:
            tree = m.node_tree
            bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
            tex = tree.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(str(HERE / "groom/ear-sss.png"))
            tex.image.colorspace_settings.name = "Non-Color"
            split = tree.nodes.new("ShaderNodeSeparateColor")
            tree.links.new(tex.outputs["Color"], split.inputs["Color"])
            tree.links.new(split.outputs["Red"], bs.inputs["Subsurface Weight"])
            bs.inputs["Subsurface Scale"].default_value = 0.013
    target = Vector((x, -z, y + 0.56))
    cam.location = target + Vector((0.63, -2.85, 0.25))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "PERSP"
    cam.data.lens = 54
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (cam.location - target).length
    cam.data.dof.aperture_fstop = 4.0
    for ob, loc in [
        (key, (-1.9, -2.6, 2.5)),
        (fill, (0.65, -2.0, 1.6)),
        (rim, (1.1, 1.4, 2.45)),
    ]:
        ob.location = target + Vector(loc)
        ob.rotation_euler = (target - ob.location).to_track_quat("-Z", "Y").to_euler()
    studio.sun.color = (1, 0.77, 0.51)
    studio.sun.energy = 2.5
    studio.lamp.rotation_euler = (
        Vector((-0.65, -0.91, -0.60)).to_track_quat("-Z", "Y").to_euler()
    )
    rim.data.energy = 170
    scene.cycles.samples = 22
    scene.render.resolution_x = 2048
    scene.render.resolution_y = 1536
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(TMP / "nursery.png")
    bpy.ops.render.render(write_still=True)

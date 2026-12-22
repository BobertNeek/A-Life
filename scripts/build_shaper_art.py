"""Build the workshop, kiln and transparent catalog portraits with Blender 5.2.

Run from the project root with blender -b --factory-startup -P scripts/build_shaper_art.py.
"""

import itertools
import json
import random
import re
from math import cos, pi, sin
from pathlib import Path

import bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
assets = root / "crates/alife_game_app/assets"
island = assets / "landscape/island-v2"
output = assets / "care/shaper"
output.mkdir(parents=True, exist_ok=True)
rng = random.Random(817)
tau = 2 * pi
scene = bpy.context.scene
materials = {}


def clear():
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def material(hexcode):
    if hexcode in materials:
        return materials[hexcode]
    m = bpy.data.materials.new(hexcode)
    rgb = [((int(hexcode[i : i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (0, 2, 4)]
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = m.diffuse_color
    bs.inputs["Roughness"].default_value = 0.76
    if hexcode == "ff7634":
        bs.inputs["Emission Color"].default_value = m.diffuse_color
        bs.inputs["Emission Strength"].default_value = 3.0
    materials[hexcode] = m
    return m


def finish(o, color, bevel):
    o.data.materials.append(material(color))
    if bevel:
        mod = o.modifiers.new("Soft edges", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return o


def solid(verts, faces, c, bevel=0.008):
    me = bpy.data.meshes.new("Clay")
    me.from_pydata(verts, [], faces)
    me.update()
    obj = bpy.data.objects.new("Craft", me)
    scene.collection.objects.link(obj)
    return finish(obj, c, bevel)


def brick(points, c, b=0.008):
    return solid(
        points, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], c, b
    )


def box(x, y, z, a, b, h, c, angle=0, bevel=0.014):
    o = brick(
        [(i * a / 2, j * b / 2, k * h / 2) for k in (-1, 1) for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]],
        c,
        bevel,
    )
    o.location = (x, y, z)
    o.rotation_euler.y = angle
    return o


def wheel(x, y, z, r, h, c, top=None, n=32, bevel=0.008):
    verts = [
        (x + rr * cos(i * tau / n), y + rr * sin(i * tau / n), zz)
        for rr, zz in [(r, z - h / 2), (r if top is None else top, z + h / 2)]
        for i in range(n)
    ]
    return solid(
        verts,
        [tuple(reversed(range(n))), tuple(range(n, n * 2))]
        + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
        c,
        bevel,
    )


def export(name):
    # Bake the bevels and batch the many blocks into one glTF primitive per finish.
    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = next(iter(scene.objects))
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.context.object.name = name
    bpy.ops.export_scene.gltf(
        filepath=str(island / "props" / f"{name}.glb"), export_format="GLB", export_texcoords=False
    )


clay = ["c3643b", "db7745", "ad5131", "bd5432", "e18450"]
stone = ["958171", "827164", "ab9582"]
timber = "693b28"
wood = "975532"
gold = "efa747"
metal = "513738"
light = "f3c98d"


def kiln():
    clear()

    def course(low, high, r, t, n, cut=0, colors=clay, depth=0.095):
        span = (tau - 2 * cut) / n
        for i in range(n):
            a = -pi / 2 + cut + i * span
            brick(
                [
                    (rr * cos(k), rr * sin(k), z)
                    for z, rad in [(low, r), (high, t)]
                    for rr, k in [(rad - depth, a), (rad, a), (rad, a + span), (rad - depth, a + span)]
                ],
                rng.choice(colors),
                0.006,
            )

    course(0.006, 0.143, 0.66, 0.66, 21, colors=stone, depth=0.22)
    wheel(0, 0, 0.075, 0.54, 0.13, metal)
    radii = [0.59, 0.59, 0.58, 0.575, 0.56, 0.54, 0.515, 0.48, 0.43, 0.36, 0.23, 0.17]
    for i, (a, b) in enumerate(itertools.pairwise(radii)):
        cut = [0.64, 0.64, 0.64, 0.64, 0.56, 0.36, 0, 0, 0, 0, 0][i]
        course(0.143 + i * 0.1, 0.243 + i * 0.1, a, b, 18 if i < 8 else 14, cut)
    # A curved lining and a deep open vault behind the front voussoirs.
    for side in [-1, 1]:
        for i in range(3):
            box(0.343 * side, -0.478, 0.2 + 0.114 * i, 0.119, 0.28, 0.114, "de8d52", bevel=0.009)
    for i in range(13):
        a, b = pi * i / 13, pi * (i + 1) / 13
        rr = 0.438 if i == 6 else 0.404
        brick(
            [
                (r * cos(k), y, 0.48 + r * sin(k))
                for y in [-0.334, -0.62]
                for r, k in [(0.28, a), (rr, a), (rr, b), (0.28, b)]
            ],
            gold if i == 6 else ["e79c61", "d8824b"][i % 2],
            0.007,
        )
    box(0, -0.631, 0.843, 0.081, 0.026, 0.081, metal, pi / 4, 0.006)
    box(0, -0.649, 0.843, 0.053, 0.018, 0.053, gold, pi / 4, 0.004)
    for z, r in [(0.36, 0.598), (0.941, 0.45)]:
        course(z, z + 0.052, r, r - 0.012, 32, 0.77 if z < 0.5 else 0.18, [metal], 0.04)
        for i in range(1, 18):
            a = i * tau / 18
            if z < 0.5 and min(a, tau - a) < 0.8:
                continue
            wheel(r * sin(a), -r * cos(a), z + 0.026, 0.014, 0.026, gold, n=8)
    course(1.24, 1.38, 0.17, 0.158, 10)
    course(1.38, 1.445, 0.20, 0.20, 12, colors=["df824e"])
    wheel(0, 0, 1.29, 0.13, 0.02, "201318")
    for i in range(58):
        x, y = rng.uniform(-0.26, 0.26), rng.uniform(-0.495, 0.23)
        box(
            x,
            y,
            0.155 + rng.random() * 0.021,
            0.07,
            0.09,
            0.052,
            rng.choice(["ff7634", "742e23", "431f1c"]),
            rng.random(),
            0.015,
        )
    export("egg_incubator_cradle")


def pot(x, y, z, h, c):
    wheel(x, y, z + h * 0.33, h * 0.27, h * 0.66, c, h * 0.46, 14)
    wheel(x, y, z + h * 0.78, h * 0.46, h * 0.24, c, h * 0.27, 14)
    wheel(x, y, z + h * 0.95, h * 0.32, h * 0.1, c, n=14)
    wheel(x, y, z + h, h * 0.235, 0.007, "301e1d", n=14)


def studio():
    clear()
    box(0, 0, 0.07, 4.18, 3.28, 0.16, stone[0])
    for i in range(9):
        box(-1.84 + i * 0.46, -1.58, 0.14, 0.45, 0.22, 0.24, rng.choice(stone))
    for x in [-1.85, 1.85]:
        box(x, 0, 1.2, 0.15, 2.84, 2.05, light)
        for y in [-1.42, 0.05, 1.42]:
            box(x, y, 1.24, 0.21, 0.22, 2.24, timber)
            box(x, y, 0.31, 0.32, 0.34, 0.38, rng.choice(stone))
    box(0, 1.42, 1.2, 3.72, 0.16, 2.05, light)
    box(1.16, -1.42, 1.19, 1.31, 0.17, 2.05, light)
    box(0.45, -1.43, 1.26, 0.19, 0.22, 2.22, timber)
    for y in (-1.45, 1.45):
        box(0, y, 2.22, 4.18, 0.19, 0.21, timber)
        box(0, y, 2.8, 0.14, 0.18, 1.06, wood)
        for side in [-1, 1]:
            box(0.94 * side, y, 2.79, 2.33, 0.2, 0.17, timber, side * 0.51)
            box(1.54 * side, y, 1.94, 0.78, 0.165, 0.13, wood, -side * 0.80)
        for side in [-1, 1]:
            for i in range(6):
                box(
                    side * (0.16 + i * 0.31),
                    y + 0.022,
                    2.28 + (5 - i) * 0.086,
                    0.309,
                    0.092,
                    0.16 + (5 - i) * 0.172,
                    wood,
                )
    for side in [-1, 1]:
        for i in range(6):
            x = 0.217 + i * 0.345
            z = 3.44 - 0.57 * x
            box(side * x, 0, z - 0.083, 0.46, 3.57, 0.13, timber, side * 0.52)
            for j in range(13):
                box(side * x, -1.68 + j * 0.28, z, 0.445, 0.278, 0.1, rng.choice(clay), side * 0.44, 0.032)
                box(
                    side * x,
                    -1.795 + j * 0.28,
                    z + 0.051,
                    0.455,
                    0.085,
                    0.105,
                    rng.choice(clay),
                    side * 0.44,
                    0.039,
                )
    for j in range(13):
        box(0, -1.68 + j * 0.28, 3.479, 0.24, 0.278, 0.19, "e68a51", 0, 0.075)
    for x in [-1.56, 0.18]:
        for y in [-1.32, -0.86]:
            box(x, y, 0.53, 0.105, 0.105, 0.81, wood)
    box(-0.69, -1.12, 0.94, 1.98, 0.66, 0.125, wood)
    wheel(-0.72, -1.1, 1.04, 0.28, 0.085, stone[2])
    pot(-0.72, -1.1, 1.08, 0.39, "bd572f")
    for z in [0.62, 1.21, 1.8]:
        box(-0.65, 0.99, z, 2.13, 0.48, 0.08, wood)
        for i in range(5):
            pot(-1.46 + 0.395 * i, 0.94, z + 0.04, rng.uniform(0.23, 0.41), rng.choice(clay + [gold, "408986"]))
    box(1.16, -1.536, 1.28, 0.93, 0.08, 1.04, timber)
    for i in [-1, 1]:
        for j in [-1, 1]:
            box(1.16 + 0.213 * i, -1.59, 1.28 + 0.235 * j, 0.35, 0.063, 0.40, "ffb346")
    box(1.16, -1.6, 0.74, 1.06, 0.25, 0.104, wood)
    box(-1.62, -1.63, 1.67, 0.53, 0.06, 0.88, "337676")
    box(-1.62, -1.68, 1.67, 0.258, 0.025, 0.258, gold, pi / 4)
    box(-1.62, -1.71, 1.67, 0.162, 0.018, 0.162, "337676", pi / 4)
    pot(1.49, -1.45, 0.26, 0.55, "338587")
    pot(0.90, -1.45, 0.26, 0.35, "d66a39")
    export("studio")


def portrait(name, path):
    clear()
    bpy.ops.import_scene.gltf(filepath=str(path))
    for obj in list(scene.objects):
        if obj.type == "MESH" and ("_L1" in obj.name or "_L2" in obj.name or "_L3" in obj.name):
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()
    points = [o.matrix_world @ Vector(v) for o in scene.objects if o.type == "MESH" for v in o.bound_box]
    center = Vector([(min(v[i] for v in points) + max(v[i] for v in points)) / 2 for i in range(3)])
    size = max((v - center).length for v in points)
    camera = bpy.data.cameras.new("Catalog")
    cam = bpy.data.objects.new("Catalog", camera)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.location = center + Vector((0.49, -1, 0.46)) * size * 3
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    camera.type = "ORTHO"
    camera.clip_end = size * 20
    camera.clip_start = 0.001
    bpy.context.view_layer.update()
    view = cam.matrix_world.inverted()
    coords = [
        view @ (o.matrix_world @ v.co) for o in scene.objects if o.type == "MESH" for v in o.data.vertices
    ]
    (l, r), (b, t) = [(min(v[i] for v in coords), max(v[i] for v in coords)) for i in range(2)]
    camera.ortho_scale = max((t - b) * 1.25, r - l) * 1.05
    cam.location += cam.rotation_euler.to_matrix() @ Vector(((l + r) / 2, (b + t) / 2, 0))
    for pos, energy, color in [((-3, -4, 6), 4.4, (1, 0.87, 0.71)), ((2, 3, 4), 3, (1, 0.82, 0.67))]:
        bpy.ops.object.light_add(type="SUN", location=pos)
        sun = bpy.context.object
        sun.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        sun.data.energy = energy
        sun.data.angle = 0.28
        sun.data.color = color
    print("Camera bounds", name, round(size, 2), round(camera.ortho_scale, 2), len(scene.objects), flush=True)
    scene.render.filepath = str(output / f"{name}.png")
    bpy.ops.render.render(write_still=True)


kiln()
studio()
scene.render.engine = "CYCLES"
scene.cycles.samples = 4
scene.cycles.max_bounces = 2
scene.cycles.use_denoising = True
scene.render.film_transparent = True
scene.render.resolution_x = 240
scene.render.resolution_y = 192
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.world.use_nodes = True
# Soft sky fill. Directional light is installed for every portrait.
scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.86, 0.83, 0.78, 1)
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
paths = {r["kind"]: assets / r["asset"] for r in json.loads((island / "props-v2.json").read_text())}
paths["studio"] = island / "props/studio.glb"

src = (root / "crates/alife_world/src/headless/island_dressing/village.rs").read_text()
for name in dict.fromkeys(
    ["studio", "egg_incubator_cradle"]
    + re.findall('"([a-z_]+)"', src[src.index("pub const STRUCTURES") : src.index("fn produce")])
):
    portrait(name, paths[name])

# Keep provenance and integrity checks in sync with these two authored models.
manifest = assets / "production_voxel_v1/production_asset_manifest.json"
data = json.loads(manifest.read_text(encoding="utf-8"))
entries = data["entries"]
kiln_entry = next(e for e in entries if e["asset_id"] == "approved-island-egg-incubator-cradle")
for key in ["egg_incubator_cradle", "studio"]:
    file = island / "props" / f"{key}.glb"
    local = file.relative_to(root).as_posix()
    entry = next((e for e in entries if e["local_path"] == local), None)
    if entry is None:
        entry = dict(kiln_entry, local_path=local, asset_id="approved-island-studio")
        entries.insert(entries.index(kiln_entry) + 1, entry)
    payload = file.read_bytes()
    digest = 0xCBF29CE484222325
    for byte in payload:
        digest = ((digest ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    entry.update(
        digest=f"fnv1a64:{digest:016x}",
        size_bytes=len(payload),
        generator={
            "config_path": "scripts/build_shaper_art.py",
            "date": "2026-12-22",
            "seed": "817",
            "tool": "Blender pottery workshop and firing kiln",
        },
    )
manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")

"""Render actual shipping GLBs in Blender, then assemble the labelled review sheets.

blender -b -P scripts/render_sanctuary_pack.py -- [--draft] [--views 1 2 3 4]
"""

import argparse
import itertools
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ISLAND = ROOT / "crates/alife_game_app/assets/landscape/island-v2"
PACK = ISLAND / "sanctuary"
REVIEW = ROOT / "docs/media/assets-v2-review"
TREES = [
    "lantern_pear_tree",
    "hearth_oak",
    "autumn_maple",
    "silver_birch",
    "highland_pine",
    "sun_fig_tree",
    "golden_peach_tree",
    "river_willow",
    "coastal_cypress",
]
PROPS = [
    "wooden_bridge",
    "stepping_stones",
    "lineage_shrine",
    "volcanic_emberstone",
    "trail_cairn",
    "mossy_boulder_a",
    "mossy_boulder_b",
    "bramble_thicket",
]
FILES = [
    "01_trees_lineup",
    "02_mother_tree_and_pavilion",
    "03_landmarks_and_hazards",
    "04_nursery_dressed_preview",
]


def compose(parts, dest, views):
    from PIL import Image, ImageDraw, ImageFont

    def font(size, serif=False):
        for family in (
            ("georgia.ttf", "DejaVuSerif.ttf")
            if serif
            else ("segoeui.ttf", "DejaVuSans.ttf")
        ):
            try:
                return ImageFont.truetype(family, size)
            except OSError:
                pass
        return ImageFont.load_default(size=size)

    titles = ["Trees of the island", "Sanctuary shelters", "Stone, timber and thorn"]
    groups = {
        2: (
            2,
            ["ancient_mother_tree", "hearth_pavilion", "den_inside", "hearth_inside"],
        ),
        3: (4, PROPS),
    }
    captions = {
        "ancient_mother_tree": "Ancient Mother-Tree",
        "hearth_pavilion": "Hearth Pavilion",
        "den_inside": "Moss-lined root den",
        "hearth_inside": "Warm Stone Hearth",
    }
    for index in sorted(set(views) & {1, 2, 3}):
        if index == 1:
            layout = json.loads((parts / "lineup-rows.json").read_text())
            strips = [
                Image.open(parts / f"tree-row-{i}.png").convert("RGB") for i in range(2)
            ]
            w = strips[0].width
            pad = round(w * 0.016)
            top = round(w * 0.039)
            bar = round(w * 0.021)
            sheet = Image.new(
                "RGB",
                (w + 2 * pad, top + sum(im.height + bar for im in strips) + pad),
                (246, 242, 230),
            )
            draw = ImageDraw.Draw(sheet)
            draw.text(
                (pad, top * 0.14),
                titles[0],
                font=font(round(top * 0.58), True),
                fill=(54, 54, 37),
            )
            draw.text(
                (sheet.width - pad, top * 0.51),
                "Common scale  /  Hearthling height 1.0 m",
                font=font(round(top * 0.26)),
                fill=(82, 84, 63),
                anchor="rm",
            )
            y = top
            for row, im in zip(layout, strips):
                sheet.paste(im, (pad, y))
                y += im.height
                for name, x in row:
                    draw.text(
                        (pad + x * w, y + bar * 0.42),
                        name.replace("_", " ").title(),
                        font=font(round(bar * 0.49), True),
                        fill=(53, 58, 40),
                        anchor="mm",
                    )
                y += bar
            sheet.save(dest / (FILES[0] + ".png"))
            continue
        cols, names = groups[index]
        rows = math.ceil(len(names) / cols)
        ims = [Image.open(parts / (name + ".png")).convert("RGB") for name in names]
        w, h = ims[0].size
        gap = max(5, round(w * 0.010))
        bar = max(24, round(w * 0.055))
        pad = max(12, round(w * 0.032))
        top = round(w * 0.105)
        sheet = Image.new(
            "RGB",
            (
                cols * w + (cols - 1) * gap + 2 * pad,
                rows * (h + bar) + (rows - 1) * gap + top + pad,
            ),
            (246, 242, 230),
        )
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (pad, top * 0.15),
            titles[index - 1],
            font=font(round(top * 0.53), True),
            fill=(54, 54, 37),
        )
        for k, (name, im) in enumerate(zip(names, ims)):
            x = pad + k % cols * (w + gap)
            y = top + k // cols * (h + bar + gap)
            sheet.paste(im, (x, y))
            draw.text(
                (x + 4, y + h + bar * 0.10),
                captions.get(name, name.replace("_", " ").title()),
                font=font(round(bar * 0.69), True),
                fill=(53, 58, 40),
            )
        sheet.save(dest / (FILES[index - 1] + ".png"))


if "--compose" in sys.argv:
    at = sys.argv.index("--compose")
    compose(
        Path(sys.argv[at + 1]),
        Path(sys.argv[at + 2]),
        list(map(int, sys.argv[at + 3 :])),
    )
    raise SystemExit

import bpy
import numpy as np
from mathutils import Vector

parser = argparse.ArgumentParser()
parser.add_argument("--draft", action="store_true")
parser.add_argument("--views", nargs="+", type=int, default=[1, 2, 3, 4])
args = parser.parse_args(
    sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
)
parts = Path(tempfile.gettempdir()) / (
    "sanctuary-draft-plates" if args.draft else "sanctuary-full-plates"
)
dest = parts if args.draft else REVIEW
parts.mkdir(exist_ok=True, parents=True)
dest.mkdir(exist_ok=True, parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA", "HIP", "METAL"):
    try:
        prefs.compute_device_type = kind
        prefs.refresh_devices()
        gpu = [d for d in prefs.devices if d.type == kind]
        if gpu:
            for d in prefs.devices:
                d.use = d in gpu
            scene.cycles.device = "GPU"
            break
    except (TypeError, RuntimeError):
        continue
scene.cycles.samples = 4 if args.draft else 16
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 5
scene.cycles.transparent_max_bounces = 12
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX"
world = bpy.data.worlds.new("Daylight")
scene.world = world
world.use_nodes = True
ambient = world.node_tree.nodes["Background"]
ambient.inputs[0].default_value = (0.73, 0.83, 1, 1)
ambient.inputs[1].default_value = 0.73


def light(name, kind, loc, energy, color, size):
    l = bpy.data.lights.new(name, kind)
    l.energy = energy
    l.color = color
    if kind == "SUN":
        l.angle = size
    else:
        l.shape = "DISK"
        l.size = size
    ob = bpy.data.objects.new(name, l)
    scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


sun = light("Low golden sun", "SUN", (-8, -7, 13), 2.45, (1, 0.88, 0.69), 0.14)
fill = light("Warm sky bounce", "AREA", (2, -8, 10), 600, (1, 0.95, 0.82), 11)
bpy.ops.mesh.primitive_plane_add(size=1100)
floor = bpy.context.object
floor.name = "Studio floor"
mat = bpy.data.materials.new("Limestone studio")
mat.use_nodes = True
shader = mat.node_tree.nodes.get("Principled BSDF")
shader.inputs["Base Color"].default_value = (0.56, 0.54, 0.43, 1)
shader.inputs["Roughness"].default_value = 0.98
floor.data.materials.append(mat)
camera = bpy.data.objects.new("Review lens", bpy.data.cameras.new("Review lens"))
scene.collection.objects.link(camera)
scene.camera = camera
camera.data.clip_end = 4000
assets = {}
instances = []


def library(name):
    if name in assets:
        return assets[name]
    creature = name == "hearthling"
    path = (
        ROOT / "crates/alife_game_app/assets/creatures/hearthling/hearthling.glb"
        if creature
        else PACK / (name + ".glb")
    )
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    obs = list(set(bpy.data.objects) - before)
    bpy.context.view_layer.update()
    groups = {}
    for ob in obs:
        if (
            creature
            and ob.type == "MESH"
            and not ob.name.startswith("Hearthling_Runtime")
        ):
            continue
        match = re.search(r"_L(\d+)(?:\.\d+)?$", ob.name)
        lod = int(match[1]) if match else 0
        if not creature and not match:
            continue
        if lod not in groups:
            groups[lod] = bpy.data.collections.new(name + f" collection {lod}")
        for col in list(ob.users_collection):
            col.objects.unlink(ob)
        groups[lod].objects.link(ob)
        ob.hide_set(False)
    groups["bounds"] = bounds(groups[0].objects)
    assets[name] = groups
    return groups


def bounds(objs):
    points = []
    for ob in objs:
        if ob.type == "MESH":
            points.extend([ob.matrix_world @ Vector(p) for p in ob.bound_box])
    arr = np.array(points)
    return arr.min(0), arr.max(0)


def instance(name, loc=(0, 0, 0), scale=1, rotation=0, lod=0):
    group = library(name)[lod]
    ob = bpy.data.objects.new(name + " instance", None)
    ob.instance_type = "COLLECTION"
    ob.instance_collection = group
    ob.location = loc
    ob.scale = (scale,) * 3
    ob.rotation_euler.z = rotation
    scene.collection.objects.link(ob)
    instances.append(ob)
    return ob


def clear():
    for ob in instances:
        bpy.data.objects.remove(ob, do_unlink=True)
    instances.clear()


def aim(eye, target):
    camera.location = eye
    camera.rotation_euler = (
        (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    )


def capture(path, w, h):
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 40 if args.draft else 100
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("PROOF", path, flush=True)


def actor(x, y, z=0, turn=-0.38):
    lo, hi = library("hearthling")["bounds"]
    scale = 1 / (hi[2] - lo[2])
    instance("hearthling", (x, y, z - lo[2] * scale), scale, turn)


def studio(name, w, h, normal=(0.33, -1, 0.31), close=None):
    clear()
    lo, hi = library(name)["bounds"]
    instance(name)
    floor.location.z = -0.004
    if name == "wooden_bridge":
        bridge_banks()
    n = Vector(normal).normalized()
    if close:
        target = Vector(close[0])
        span = close[1]
        if name == "ancient_mother_tree":
            actor(-1.05, 0.34, 0.075, -0.57)
            actor(0.72, -1.02, 0.075, 0.48)
    else:
        if name in ("ancient_mother_tree", "hearth_pavilion"):
            actor(1.05 if name == "ancient_mother_tree" else -2.12, -2.47)
        target = Vector((lo + hi) / 2)
        corners = np.array(
            [
                [x, y, z]
                for x in [lo[0], hi[0]]
                for y in [lo[1], hi[1]]
                for z in [lo[2], hi[2]]
            ]
        )
        right = np.array(n.cross(Vector((0, 0, 1))).normalized())
        up = np.cross(right, np.array(n))
        span = max(np.ptp(corners @ right), np.ptp(corners @ up) * w / h) * 1.08
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = span
    aim(target + n * 50, target)
    capture(parts / ((close[2] if close else name) + ".png"), w, h)


def bridge_banks():
    # Two abutments sit at different elevations. Show the actual river section
    # below the exported bridge, with a cut face at the edge of the studio plate.
    raw = (ROOT / "crates/alife_world/assets/island-v2.bin").read_bytes()
    n, _, ox, oz, step, _ = struct.unpack_from("<IIfffI", raw, 8)
    height = np.frombuffer(raw[32:], "<f4").reshape(n, n)

    def surface(x, y):
        u, v = (15 + x - ox) / step, (130 - y - oz) / step
        i, j = int(u), int(v)
        u -= i
        v -= j
        return (
            (1 - max(u, v)) * height[j, i]
            + min(u, v) * height[j + 1, i + 1]
            + max(u - v, 0) * height[j, i + 1]
            + max(v - u, 0) * height[j + 1, i]
        )

    base = surface(0, 0)
    xs = np.linspace(-11.7, 11.7, 49)
    ys = np.linspace(-2.05, 2.05, 11)
    vertices = [(x, y, surface(x, y) - base - 0.025) for y in ys for x in xs]
    floor.location.z = min(point[2] for point in vertices) - 0.28
    faces = []
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            k = j * len(xs) + i
            faces.append((k, k + 1, k + 1 + len(xs), k + len(xs)))
    boundary = [
        *range(len(xs)),
        *(j * len(xs) + len(xs) - 1 for j in range(1, len(ys))),
        *(len(vertices) - i - 2 for i in range(len(xs) - 1)),
        *(j * len(xs) for j in range(len(ys) - 2, 0, -1)),
    ]
    for k, i in enumerate(boundary):
        b = boundary[(k + 1) % len(boundary)]
        u = len(vertices)
        vertices.extend(
            [
                (vertices[i][0], vertices[i][1], floor.location.z),
                (vertices[b][0], vertices[b][1], floor.location.z),
            ]
        )
        faces.append((i, b, u + 1, u))
    # Extend the water across the section, letting the terrain mask the dry
    # banks. The near and far cuts show the depth of the submerged channel.
    water_z = 10.7 - base
    water = [
        (x, y, water_z)
        for x, y in [(xs[0], ys[0]), (xs[-1], ys[0]), (xs[-1], ys[-1]), (xs[0], ys[-1])]
    ]
    water_faces = [(0, 1, 2, 3)]
    for y in (ys[0], ys[-1]):
        for a, b in itertools.pairwise(xs):
            za, zb = (surface(x, y) - base - 0.025 for x in (a, b))
            if min(za, zb) >= water_z:
                continue
            if za > water_z:
                a, za = a + (b - a) * (water_z - za) / (zb - za), water_z
            elif zb > water_z:
                b, zb = a + (b - a) * (water_z - za) / (zb - za), water_z
            i = len(water)
            water.extend([(a, y, za), (b, y, zb), (b, y, water_z), (a, y, water_z)])
            water_faces.append((i, i + 1, i + 2, i + 3))
    for key, verts, polys, tint in [
        ("Crossing banks", vertices, faces, (0.20, 0.24, 0.12)),
        (
            "Crossing water",
            water,
            water_faces,
            (0.065, 0.25, 0.22),
        ),
    ]:
        data = bpy.data.meshes.new(key)
        data.from_pydata(verts, [], polys)
        ob = bpy.data.objects.new(key, data)
        scene.collection.objects.link(ob)
        instances.append(ob)
        material = bpy.data.materials.new(key)
        material.use_nodes = True
        material.node_tree.nodes["Principled BSDF"].inputs[
            "Base Color"
        ].default_value = (*tint, 1)
        ob.data.materials.append(material)


def tree_lineup():
    # Place each root at its real height on one floor. Both rows use the same
    # orthographic scale and pixel density; the two shorter orchard trees stay small.
    placements = []
    for row in (TREES[:5], TREES[5:]):
        cursor = 0.0
        positions = []
        for name in row:
            lo, hi = library(name)["bounds"]
            origin = cursor - lo[0]
            positions.append((name, origin, (hi[0] + lo[0]) * 0.5 + origin))
            cursor = origin + hi[0] + 1.4
        placements.append((positions, cursor - 0.8))
    span = max(end for _, end in placements) + 2.8
    layout = []
    for idx, (positions, end) in enumerate(placements):
        clear()
        shift = -end * 0.5
        for name, x, _ in positions:
            instance(name, (x + shift, 0, 0))
        actor(shift - 0.70, -0.50)
        vertical = 15.85 if idx == 0 else 11.85
        target = Vector((0, 0, vertical * 0.45))
        normal = Vector((0, -1, 0.12)).normalized()
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = span
        aim(target + normal * 90, target)
        w = 4200
        h = round(w * vertical / span)
        capture(parts / f"tree-row-{idx}.png", w, h)
        layout.append(
            [
                (name, float(0.5 + (center + shift) / span))
                for name, _, center in positions
            ]
        )
    (parts / "lineup-rows.json").write_text(json.dumps(layout))


if 1 in args.views:
    tree_lineup()
if 2 in args.views:
    for name in ("ancient_mother_tree", "hearth_pavilion"):
        studio(name, 1450, 970, normal=(0.16, -1, 0.20))
    studio(
        "ancient_mother_tree",
        1450,
        970,
        normal=(0.08, -1, 0.08),
        close=((0, -0.35, 2.1), 9.0, "den_inside"),
    )
    studio(
        "hearth_pavilion",
        1450,
        970,
        normal=(0.14, -1, 0.12),
        close=((0, 2.04, 1.42), 5.4, "hearth_inside"),
    )
if 3 in args.views:
    for name in PROPS:
        studio(
            name,
            930,
            730,
            normal=(0.25, -1, 0.55) if name != "lineage_shrine" else (0.24, -1, 0.25),
        )


def on_island():
    clear()
    floor.hide_render = True
    fill.hide_render = True
    # Read original terrain triangles and their baked UVs through the same GLBs as the game.
    for filename in ("terrain-chunks", "inland-water", "surface-detail"):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(ISLAND / (filename + ".glb")))
        for ob in set(bpy.data.objects) - before:
            if ob.type != "MESH":
                continue
            if filename == "terrain-chunks":
                match = re.match(r"Island_(\d+)_(\d+)_L(\d+)", ob.name)
                if not match:
                    continue
                i, j, lod = map(int, match.groups())
                xc, zc = -405 + i * 90, -405 + j * 90
                preferred = 0 if math.hypot(xc - 55, zc - 199) < 105 else 1
                if lod != preferred:
                    ob.hide_render = True
                    continue
            for col in list(ob.users_collection):
                col.objects.unlink(ob)
            scene.collection.objects.link(ob)
            ob.hide_set(False)
    raw = (ROOT / "crates/alife_world/assets/island-v2.bin").read_bytes()
    n, _, ox, oz, step, _ = struct.unpack_from("<IIfffI", raw, 8)
    heights = np.frombuffer(raw[32:], "<f4").reshape(n, n)

    def ground(x, z):
        u, v = (x - ox) / step, (z - oz) / step
        i, j = int(u), int(v)
        u -= i
        v -= j
        return float(
            (1 - max(u, v)) * heights[j, i]
            + min(u, v) * heights[j + 1, i + 1]
            + max(u - v, 0) * heights[j, i + 1]
            + max(v - u, 0) * heights[j + 1, i]
        )

    def place(name, x, z, scale=1, rotation=0, lod=0, offset=0):
        instance(name, (x, -z, ground(x, z) + offset), scale, rotation, lod)

    place("wooden_bridge", 15, 130)
    place("hearth_pavilion", 83, 184, rotation=-0.22, offset=-0.22)
    actor(83, -187, ground(83, 187))
    place("lineage_shrine", 106, 194, rotation=-0.37, offset=-0.06)
    for k in range(5):
        x = 13 + k * 5.5
        z = 217 + 0.17 * (x - 13)
        groups = library("stepping_stones")[0]
        for i in range(1, 6):
            pieces = [
                ob for ob in groups.objects if ob.name.startswith(f"Flagstone_{i}_")
            ]
            lo, hi = bounds(pieces)
            px, py = (lo[:2] + hi[:2]) * 0.5
            for ob in pieces:
                duplicate = ob.copy()
                duplicate.data = ob.data
                scene.collection.objects.link(duplicate)
                instances.append(duplicate)
                duplicate.location = (x, -z, ground(x + px, z - py) - 0.025)
    rng = np.random.default_rng(42)
    for name, x, z, scale in [
        ("hearth_oak", 106, 167, 1.1),
        ("hearth_oak", 109, 186, 1.05),
        ("hearth_oak", 74, 165, 0.92),
        ("hearth_oak", 67, 200, 0.85),
        ("lantern_pear_tree", 74, 188, 1.12),
        ("lantern_pear_tree", 99, 187, 1),
        ("golden_peach_tree", 91, 196, 0.96),
        ("river_willow", -3, 151, 0.82),
        ("silver_birch", -13, 121, 1.05),
        ("river_willow", -10, 110, 0.94),
        ("hearth_oak", -14, 169, 0.9),
        ("hearth_oak", 103, 209, 0.83),
    ]:
        place(name, x, z, scale, rng.uniform(-1, 1), offset=-0.045)
    for name, cx, cz, count, sd in [
        ("hearth_oak", -130, 142, 33, (36, 27)),
        ("autumn_maple", -125, 127, 15, (41, 20)),
        ("hearth_oak", -47, 161, 11, (12, 11)),
        ("lantern_pear_tree", 108, 83, 18, (19, 13)),
        ("silver_birch", -52, 7, 13, (22, 11)),
        ("highland_pine", -146, -157, 54, (43, 27)),
        ("highland_pine", 44, -200, 18, (20, 15)),
        ("sun_fig_tree", 218, -63, 21, (22, 19)),
    ]:
        for _ in range(count):
            x, z = rng.normal((cx, cz), sd)
            y = ground(x, z)
            slope = math.hypot(ground(x + 1, z) - y, ground(x, z + 1) - y)
            if y > 18.5 and slope < 0.58:
                place(
                    name,
                    x,
                    z,
                    rng.uniform(0.77, 1.14),
                    rng.uniform(-math.pi, math.pi),
                    2,
                    offset=-0.20,
                )
    # Horizon with a softly coloured sunlit sky.
    world = scene.world.node_tree
    bg = world.nodes["Background"]
    bg.inputs[0].default_value = (0.62, 0.78, 1, 1)
    bg.inputs[1].default_value = 0.65
    sky = world.nodes.new("ShaderNodeTexSky")
    if hasattr(sky, "sun_disc"):
        sky.sun_disc = False
    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = 0.58
    skybg = world.nodes.new("ShaderNodeBackground")
    skybg.inputs[1].default_value = 0.15
    world.links.new(sky.outputs[0], skybg.inputs[0])
    mix = world.nodes.new("ShaderNodeMixShader")
    ray = world.nodes.new("ShaderNodeLightPath")
    world.links.new(ray.outputs["Is Camera Ray"], mix.inputs[0])
    world.links.new(bg.outputs[0], mix.inputs[1])
    world.links.new(skybg.outputs[0], mix.inputs[2])
    world.links.new(mix.outputs[0], world.nodes["World Output"].inputs[0])
    scene.cycles.samples = 5 if args.draft else 24
    camera.data.type = "PERSP"
    camera.data.lens = 27
    aim((82, -260, 24), (36.5, -171, 21.5))
    capture(dest / (FILES[3] + ".png"), 2880, 1660)


if 4 in args.views:
    on_island()
subprocess.run(
    [
        "python",
        str(Path(__file__).resolve()),
        "--compose",
        str(parts),
        str(dest),
        *map(str, args.views),
    ],
    check=True,
)

"""Blender background review of the actual v2 terrain and inland water exports.

blender -b -P scripts/render_island_v2.py -- [--draft] [--view 1 3]
"""

import argparse
import math
import struct
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "crates/alife_game_app/assets/landscape/island-v2"
parser = argparse.ArgumentParser()
parser.add_argument("--draft", action="store_true")
parser.add_argument("--view", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
args = parser.parse_args(
    sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
)
review = (
    Path(tempfile.gettempdir()) / "alife-island-v2-drafts"
    if args.draft
    else ROOT / "docs/media/island-v2-review"
)
review.mkdir(exist_ok=True, parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(ASSETS / "terrain-chunks.glb"))
scene = bpy.context.scene
chunks = [o for o in bpy.data.objects if o.type == "MESH"]
assert len(chunks) == 300
# glTF scenes are alternate LODs; importers may store them in other scenes.
for ob in chunks:
    for collection in list(ob.users_collection):
        collection.objects.unlink(ob)
    scene.collection.objects.link(ob)
    ob.hide_set(False)
bpy.ops.import_scene.gltf(filepath=str(ASSETS / "inland-water.glb"))
bpy.ops.import_scene.gltf(filepath=str(ASSETS / "surface-detail.glb"))
cover = [o for o in bpy.data.objects if o.name.startswith("Groundcover_")]
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA", "HIP", "METAL"):
    try:
        prefs.compute_device_type = kind
        prefs.refresh_devices()
        gpu = [d for d in prefs.devices if d.type == kind]
        if gpu:
            for device in prefs.devices:
                device.use = device in gpu
            scene.cycles.device = "GPU"
            break
    except (TypeError, RuntimeError):
        continue
scene.cycles.samples = 5 if args.draft else 22
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 4
scene.view_settings.view_transform = "AgX"
scene.render.image_settings.file_format = "PNG"
scene.world = bpy.data.worlds.new("Coastal sky")
scene.world.use_nodes = True
world = scene.world.node_tree
sky = world.nodes.new("ShaderNodeTexSky")
# Use the bundled physical sky including the horizon; a separate sun controls shadows.
if hasattr(sky, "sun_disc"):
    sky.sun_disc = False
if hasattr(sky, "sun_elevation"):
    sky.sun_elevation = 0.58
if hasattr(sky, "sun_rotation"):
    sky.sun_rotation = 2.3
ambient = world.nodes["Background"]
ambient.inputs["Color"].default_value = (0.46, 0.66, 0.87, 1)
ambient.inputs["Strength"].default_value = 0.44
sky_bg = world.nodes.new("ShaderNodeBackground")
sky_bg.inputs["Strength"].default_value = 0.15
world.links.new(sky.outputs[0], sky_bg.inputs["Color"])
mix_sky = world.nodes.new("ShaderNodeMixShader")
light_path = world.nodes.new("ShaderNodeLightPath")
visible_sky = world.nodes.new("ShaderNodeMath")
visible_sky.operation = "MAXIMUM"
world.links.new(light_path.outputs["Is Camera Ray"], visible_sky.inputs[0])
world.links.new(light_path.outputs["Is Glossy Ray"], visible_sky.inputs[1])
world.links.new(visible_sky.outputs[0], mix_sky.inputs[0])
world.links.new(ambient.outputs[0], mix_sky.inputs[1])
world.links.new(sky_bg.outputs[0], mix_sky.inputs[2])
world.links.new(mix_sky.outputs[0], world.nodes["World Output"].inputs["Surface"])
sun = bpy.data.lights.new("Afternoon sun", "SUN")
sun.energy = 3.15
sun.angle = math.radians(5)
sun.color = (1, 0.91, 0.77)
lamp = bpy.data.objects.new("Afternoon sun", sun)
scene.collection.objects.link(lamp)
lamp.rotation_euler = Vector((0.82, 0.51, -0.83)).to_track_quat("-Z", "Y").to_euler()

raw = (ROOT / "crates/alife_world/assets/island-v2.bin").read_bytes()
n, m, ox, oz, step, _ = struct.unpack_from("<IIfffI", raw, 8)
h = np.frombuffer(raw, dtype="<f4", offset=32, count=n * m).reshape(m, n)


def ground(x, z):
    c, r = (x - ox) / step, (z - oz) / step
    i, j = int(c), int(r)
    u, v = c - i, r - j
    a, b, c, d = h[j, i], h[j, i + 1], h[j + 1, i + 1], h[j + 1, i]
    return a + (b - a) * u + (c - b) * v if u >= v else a + (c - d) * u + (d - a) * v


def ocean():
    # The render sea is at simulation datum. Bathymetry tints the shallows;
    # this review light rig and ocean shader are not exported game assets.
    ax = np.r_[-16000, np.linspace(-450, 450, n), 16000]
    x, z = np.meshgrid(ax, ax)
    bed = np.pad(h, 1, constant_values=-21)
    dep = np.maximum(0, -bed)
    # Continuous boundary with the large exterior faces, including their normals.
    t = np.minimum(dep / 10, 1) ** 0.75
    edge = np.clip((np.maximum(abs(x), abs(z)) - 412) / 34, 0, 1)
    t += (1 - t) * edge
    tint = (1 - t[..., None]) * np.array([0.13, 0.57, 0.48]) + t[..., None] * [
        0.010,
        0.082,
        0.145,
    ]
    ids = np.arange(x.size).reshape(x.shape)
    faces = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), axis=-1)
    data = bpy.data.meshes.new("Mean sea level")
    data.from_pydata(
        np.column_stack((x.ravel(), -z.ravel(), np.zeros(x.size))).tolist(),
        [],
        faces.reshape(-1, 4).tolist(),
    )
    attr = data.color_attributes.new(
        name="Bathymetry", type="FLOAT_COLOR", domain="POINT"
    )
    attr.data.foreach_set(
        "color",
        np.column_stack((tint.reshape(-1, 3), np.ones(x.size))).astype("f").ravel(),
    )
    depth = data.attributes.new("Water depth", "FLOAT", "POINT")
    depth.data.foreach_set("value", dep.astype("f").ravel())
    ob = bpy.data.objects.new("Sea level 0 m", data)
    scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("Shelf sea")
    data.materials.append(mat)
    mat.use_nodes = True
    tree = mat.node_tree
    surf = tree.nodes["Principled BSDF"]
    surf.inputs["Roughness"].default_value = 0.18
    surf.inputs["IOR"].default_value = 1.333
    color = tree.nodes.new("ShaderNodeVertexColor")
    color.layer_name = "Bathymetry"
    pos = tree.nodes.new("ShaderNodeNewGeometry")
    wave = tree.nodes.new("ShaderNodeTexNoise")
    wave.inputs["Scale"].default_value = 0.76
    wave.inputs["Detail"].default_value = 2
    scale = tree.nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = (0.47, 1.8, 1)
    tree.links.new(pos.outputs["Position"], scale.inputs[0])
    tree.links.new(scale.outputs[0], wave.inputs["Vector"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.18
    tree.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], surf.inputs["Normal"])

    def math_node(op, a, b):
        node = tree.nodes.new("ShaderNodeMath")
        node.operation = op
        for i, value in enumerate((a, b)):
            if isinstance(value, (int, float)):
                node.inputs[i].default_value = value
            else:
                tree.links.new(value, node.inputs[i])
        return node.outputs[0]

    depth = tree.nodes.new("ShaderNodeAttribute")
    depth.attribute_name = "Water depth"
    drift = tree.nodes.new("ShaderNodeTexNoise")
    drift.inputs["Scale"].default_value = 0.095
    tree.links.new(pos.outputs["Position"], drift.inputs["Vector"])
    wash = math_node(
        "ADD", depth.outputs["Fac"], math_node("MULTIPLY", drift.outputs["Fac"], 1.9)
    )
    crest = math_node("ABSOLUTE", math_node("SUBTRACT", wash, 1.38), 0)
    lace = math_node(
        "MULTIPLY",
        math_node(
            "MAXIMUM", math_node("SUBTRACT", 1, math_node("MULTIPLY", crest, 1.65)), 0
        ),
        math_node("MULTIPLY", wave.outputs["Fac"], 1.65),
    )
    surf_color = tree.nodes.new("ShaderNodeMixRGB")
    tree.links.new(lace, surf_color.inputs[0])
    ripple = tree.nodes.new("ShaderNodeMixRGB")
    ripple.blend_type = "MULTIPLY"
    ripple.inputs[0].default_value = 0.55
    tree.links.new(color.outputs["Color"], ripple.inputs[1])
    tree.links.new(wave.outputs["Fac"], ripple.inputs[2])
    tree.links.new(ripple.outputs[0], surf_color.inputs[1])
    surf_color.inputs[2].default_value = (0.76, 0.90, 0.83, 1)
    tree.links.new(surf_color.outputs[0], surf.inputs["Base Color"])


ocean()
cam = bpy.data.cameras.new("Review lens")
cam.clip_end = 30000
camera = bpy.data.objects.new("Review camera", cam)
scene.collection.objects.link(camera)
scene.camera = camera
# Eye and target use game (X, elevation, Z). The home shot stands on its eastern rim.
shots = [
    ("04_lake_and_gorge", (-115, 154, 104), (5, 40, -91), 0, 32, 1),
    ("06_hot_springs_and_terraces", (-8, 140, -125), (177, 60, -148), 0, 30, 1),
    ("01_overview_south", (215, 510, 985), (0, 21, 18), 0, 37, 1),
    ("02_overview_north", (520, 720, -740), (0, 36, -84), 0, 35, 1),
    ("03_nursery_and_river", (68, ground(68, 223) + 2.0, 223), (1, 26, 7), 0, 27, 0),
    ("05_topdown_relief", (0, 1100, 0), (0, 0, 0), 910, 36, 1),
]
for name, eye, target, span, lens, lod in shots:
    number = int(name[:2])
    if number not in args.view:
        continue
    for ob in chunks:
        wanted = lod
        if number == 3:
            _, cx, cz, _ = ob.name.split("_")
            center = (-405 + 90 * int(cx), -405 + 90 * int(cz))
            wanted = int(math.hypot(center[0] - eye[0], center[1] - eye[2]) > 135)
        ob.hide_render = not ob.name.endswith(f"_L{wanted}")
        ob.hide_viewport = ob.hide_render
    for ob in cover:
        ob.hide_render = lod != 0
    camera.location = Vector((eye[0], -eye[2], eye[1]))
    aim = Vector((target[0], -target[2], target[1]))
    camera.rotation_euler = (
        (aim - camera.location).to_track_quat("-Z", "Y").to_euler()
        if number != 5
        else (0, 0, 0)
    )
    cam.type = "ORTHO" if span else "PERSP"
    cam.ortho_scale = span or 900
    cam.lens = lens
    scene.render.resolution_x = 1800 if number == 5 else 2048
    scene.render.resolution_y = 1800 if number == 5 else 1280
    scene.render.resolution_percentage = 38 if args.draft else 100
    scene.render.filepath = str(review / (name + ".png"))
    bpy.ops.render.render(write_still=True, scene=scene.name)
    print("REVIEW", scene.render.filepath, flush=True)

"""Blender proofs of the registered assets and authored placement array."""

import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_island_prop_catalog import CARE, FLORA, FOOD, GARDEN, TOYS

A = ROOT / "crates/alife_game_app/assets/landscape/island-v2"
OUT = ROOT / "docs/media/props-v2-review"
TMP = Path(tempfile.gettempdir()) / "island-props-v2-plates"
NAMES = [
    "01_foods_lineup",
    "02_toys_and_care_lineup",
    "03_flora_and_grass_fix",
    "04_full_island_dressed_overview",
]
TITLES = [
    "Island foods and the Hearthling egg",
    "Play, care and the four garden stages",
    "Island flora and meadow cover",
]
LABELS = {
    "hearthling": "Hearthling · 1 m",
    "golden_chantrelle": "Golden chantrelle",
    "celestial_sundial_ring": "Summit sundial",
    "egg_incubator_cradle": "Incubator cradle",
    "memorial_blossom_stone": "Memorial blossom stone",
    "garden_bed_wood": "Timber garden bed",
    "alpine_star_berry": "Alpine star-berry",
}


def compose(index):
    from PIL import Image, ImageDraw, ImageFont

    layout = json.loads((TMP / f"layout-{index}.json").read_text())
    images = [Image.open(TMP / (tag + ".png")).convert("RGB") for tag, _, _ in layout]
    width = images[0].width
    pad = 40
    bar = 74
    top = 125
    sheet = Image.new(
        "RGB",
        (width + 2 * pad, top + pad + sum(im.height + bar for im in images)),
        (247, 243, 231),
    )
    draw = ImageDraw.Draw(sheet)

    def font(s, serif=False):
        for name in (
            ("georgia.ttf", "DejaVuSerif.ttf")
            if serif
            else ("segoeui.ttf", "DejaVuSans.ttf")
        ):
            try:
                return ImageFont.truetype(name, s)
            except OSError:
                pass
        return ImageFont.load_default(size=s)

    ink = (59, 59, 44)
    draw.text((pad, 19), TITLES[index - 1], font=font(65, True), fill=ink)
    note = (
        "World scale in every row"
        if index != 3
        else "Botanical specimens and the shipping groundcover mesh"
    )
    draw.text((width + pad, 68), note, anchor="rm", font=font(30), fill=ink)
    y = top
    for (tag, items, caption), im in zip(layout, images):
        sheet.paste(im, (pad, y))
        y += im.height
        if caption:
            draw.text((pad, y + 10), caption, font=font(32, True), fill=ink)
        for name, x in items:
            draw.text(
                (pad + x * width, y + 8),
                LABELS.get(name, name.replace("_", " ")),
                anchor="mt",
                font=font(30, True),
                fill=ink,
            )
        y += bar
    sheet.save(OUT / (NAMES[index - 1] + ".png"))


if "--compose" in sys.argv:
    compose(int(sys.argv[-1]))
    raise SystemExit

import bpy
import numpy as np
from mathutils import Vector

cli = sys.argv[sys.argv.index("--") + 1 :] if __name__ == "__main__" and "--" in sys.argv else []
ground_only = "--grass-only" in cli
args = [] if ground_only or __name__ != "__main__" else list(map(int, cli)) if cli else [1, 2, 3, 4]
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = 9
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 4
sc.cycles.transparent_max_bounces = 8
pref = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA", "HIP", "METAL"):
    try:
        pref.compute_device_type = kind
        pref.refresh_devices()
        if any(d.type == kind for d in pref.devices):
            for d in pref.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            break
    except (RuntimeError, TypeError):
        pass
sc.world = bpy.data.worlds.new("Afternoon")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.78, 0.85, 1, 1)
sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.65
sun = bpy.data.lights.new("Warm daylight", "SUN")
sun.energy = 2.7
sun.angle = 0.10
sun.color = (1, 0.89, 0.74)
lamp = bpy.data.objects.new("Sun", sun)
sc.collection.objects.link(lamp)
lamp.rotation_euler = Vector((0.5, 0.45, -0.85)).to_track_quat("-Z", "Y").to_euler()
bpy.ops.mesh.primitive_plane_add(size=4500)
floor = bpy.context.object
mat = bpy.data.materials.new("Studio limestone")
mat.diffuse_color = (0.54, 0.53, 0.47, 1)
floor.data.materials.append(mat)
floor.location.z = -0.002
camera = bpy.data.objects.new("Review camera", bpy.data.cameras.new("Review camera"))
sc.collection.objects.link(camera)
sc.camera = camera
camera.data.clip_end = 15000
library = {}
instances = []


def load(name):
    if name in library:
        return library[name]
    path = A / "props" / (name + ".glb")
    if name == "hearthling":
        path = ROOT / "crates/alife_game_app/assets/creatures/hearthling/hearthling.glb"
    elif not path.exists():
        path = A / "sanctuary" / (name + ".glb")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    obs = set(bpy.data.objects) - before
    bpy.context.view_layer.update()
    groups = {}
    points = []
    for ob in sorted(obs, key=lambda o: o.name):
        if ob.type not in ("MESH", "LIGHT"):
            continue
        sel = re.search(r"_L([0-2])(?:\.\d+)?$", ob.name)
        if name == "hearthling":
            if not ob.name.startswith("Hearthling_Runtime"):
                continue
            lod = 0
        elif sel:
            lod = int(sel[1])
        else:
            continue
        if lod not in groups:
            groups[lod] = bpy.data.collections.new(name + f" L{lod}")
        if lod == 0 and ob.type == "MESH":
            points.extend(ob.matrix_world @ Vector(p) for p in ob.bound_box)
        for col in list(ob.users_collection):
            col.objects.unlink(ob)
        groups[lod].objects.link(ob)
        ob.hide_set(False)
    bb = np.array(points)
    lo = bb.min(0)
    hi = bb.max(0)
    library[name] = (groups, lo, hi)
    return library[name]


def place(name, x, y, z, scale=1, yaw=0, lod=0, tilt=None):
    groups, lo, hi = load(name)
    ob = bpy.data.objects.new(name, None)
    ob.instance_type = "COLLECTION"
    ob.instance_collection = groups.get(lod, groups[0])
    sc.collection.objects.link(ob)
    instances.append(ob)
    if name == "hearthling":
        scale = 1 / (hi[2] - lo[2])
        z -= lo[2] * scale
    ob.location = (x, y, z)
    ob.scale = (scale,) * 3
    if tilt:
        from mathutils import Quaternion

        normal = Vector((tilt[0], -tilt[2], tilt[1]))
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(
            normal
        ) @ Quaternion((0, 0, 1), yaw)
    else:
        ob.rotation_euler.z = yaw


def clear():
    for ob in instances:
        bpy.data.objects.remove(ob, do_unlink=True)
    instances.clear()


def shot(target, eyevec, span, path, w, h):
    target = Vector(target)
    d = Vector(eyevec).normalized()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = span
    camera.location = target + d * max(span * 2, 12)
    camera.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.resolution_percentage = 100
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("PROOF", path, flush=True)


def lineup(index, rows):
    width = 2880
    layouts = []
    for i, row in enumerate(rows):
        placements = []
        cursor = 0
        high = 0
        for name in row:
            _, lo, hi = load(name)
            s = 1 / (hi[2] - lo[2]) if name == "hearthling" else 1
            # Leave a caption-width gap even around tiny seeds and sprigs.
            min_space = {1: 0.48, 2: 1.05, 3: 1.0}[index]
            space = max((hi[0] - lo[0]) * s + 0.15, min_space)
            pos = cursor + space / 2 - (lo[0] + hi[0]) * s / 2
            placements.append((name, pos, cursor + space / 2))
            high = max(high, (hi[2] - lo[2]) * s)
            cursor += space
        layouts.append((placements, cursor, high))
    span = max(x[1] for x in layouts) * 1.045
    result = []
    for i, (placements, length, high) in enumerate(layouts):
        clear()
        for name, x, _ in placements:
            place(
                name, x - length / 2, 0, 0, yaw=0.13 if name != "hearthling" else -0.39
            )
        tag = f"{index}-row-{i}"
        vertical = high * 1.12 + (0.22 if index == 1 else 0.4)
        shot(
            (0, 0, high * 0.47),
            (0, -1, 0.27),
            span,
            TMP / (tag + ".png"),
            width,
            int(width * vertical / span),
        )
        result.append(
            [
                tag,
                [(n, float(0.5 + (cx - length / 2) / span)) for n, _, cx in placements],
                None,
            ]
        )
    return result


def terrain(cover, water=True):
    floor.hide_render = True
    for name in (
        ["terrain-chunks"]
        + (["inland-water"] if water else [])
        + (["surface-detail"] if cover else [])
    ):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(A / (name + ".glb")))
        for ob in set(bpy.data.objects) - before:
            if ob.type != "MESH":
                continue
            if name == "terrain-chunks" and not ob.name.endswith(
                "_L" + ("0" if cover else "1")
            ):
                bpy.data.objects.remove(ob, do_unlink=True)
                continue
            for col in list(ob.users_collection):
                col.objects.unlink(ob)
            sc.collection.objects.link(ob)
            ob.hide_set(False)
            instances.append(ob)
    raw = (ROOT / "crates/alife_world/assets/island-v2.bin").read_bytes()
    n = struct.unpack_from("<I", raw, 8)[0]
    return np.frombuffer(raw, "<f4", offset=32).reshape(n, n)


def grass_panels():
    clear()
    terrain(True, False)
    # Select a densely populated metre of the actual nursery colony.
    ob = next(o for o in instances if o.name.startswith("Groundcover_5_7_meadow"))
    p = np.array([tuple(v.co) for v in ob.data.vertices])
    cell = np.floor(p[:, :2] / 2).astype(int)
    good = (p[:, 0] > 47) & (p[:, 0] < 100) & (p[:, 1] < -182) & (p[:, 1] > -226)
    cells, count = np.unique(cell[good], axis=0, return_counts=True)
    chosen = cells[np.argmax(count)]
    focus = p[(cell == chosen).all(1)].mean(0)
    for tag, elev, span in [("grass-55", 55, 2.65), ("grass-eye", 11, 3.10)]:
        a = math.radians(elev)
        shot(
            focus,
            (0.28 * math.cos(a), -0.96 * math.cos(a), math.sin(a)),
            span,
            TMP / (tag + ".png"),
            2880,
            1150,
        )
    return [
        ["grass-55", [], "55° gameplay camera · Sanctuary Nursery"],
        ["grass-eye", [], "11° creature-eye view · same grass colony"],
    ]


def ocean(h):
    # Bathymetric pigment keeps the shallow inlet, sandbar and rocky coves legible.
    n = len(h)
    axis = np.r_[-4000, np.linspace(-450, 450, n), 4000]
    x, z = np.meshgrid(axis, axis)
    depth = np.maximum(0, -np.pad(h, 1, constant_values=-25))
    t = np.clip(depth / 12, 0, 1) ** 0.68
    col = (
        np.array([0.083, 0.46, 0.37]) * (1 - t[..., None])
        + np.array([0.015, 0.099, 0.16]) * t[..., None]
    )
    ids = np.arange(x.size).reshape(x.shape)
    f = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1)
    mesh = bpy.data.meshes.new("Sea shelf")
    mesh.from_pydata(
        np.c_[x.ravel(), -z.ravel(), np.zeros(x.size)].tolist(),
        [],
        f.reshape(-1, 4).tolist(),
    )
    ob = bpy.data.objects.new("Sea level", mesh)
    sc.collection.objects.link(ob)
    attr = mesh.color_attributes.new(name="Water", type="FLOAT_COLOR", domain="POINT")
    attr.data.foreach_set(
        "color", np.c_[col.reshape(-1, 3), np.ones(x.size)].astype("f").ravel()
    )
    mat = bpy.data.materials.new("Shelf sea")
    mesh.materials.append(mat)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = 0.35
    tint = tree.nodes.new("ShaderNodeVertexColor")
    tint.layer_name = "Water"
    tree.links.new(tint.outputs[0], bs.inputs["Base Color"])


def overview():
    clear()
    h = terrain(False)
    ocean(h)
    rows = json.loads((A / "props-v2.json").read_text())
    for row in rows:
        x, y, z = row["position"]
        place(
            row["kind"], x, -z, y, row["scale"], row["yaw"], 2, row.get("ground_normal")
        )
    sc.cycles.samples = 12
    shot((0, 0, 34), (0.16, -0.91, 0.81), 930, OUT / (NAMES[3] + ".png"), 3200, 2400)


if ground_only:
    # Fast iteration on the two meadow views; the rows come from the same
    # specimen-sheet renderer as a complete pass.
    layout_path = TMP / "layout-3.json"
    layout = [
        row
        for row in json.loads(layout_path.read_text())
        if not row[0].startswith("grass-")
    ]
    layout_path.write_text(json.dumps(layout + grass_panels()))
    subprocess.run(
        ["python", str(Path(__file__).resolve()), "--compose", "3"], check=True
    )

for i in args:
    if i == 4:
        overview()
        continue
    if i == 1:
        rows = [["hearthling", *FOOD[:5]], FOOD[5:11], FOOD[11:]]
    elif i == 2:
        rows = [["hearthling", *TOYS[:4]], TOYS[4:9], CARE, GARDEN]
    else:
        rows = [FLORA[:5], FLORA[5:]]
    layout = lineup(i, rows)
    if i == 3:
        layout += grass_panels()
    (TMP / f"layout-{i}.json").write_text(json.dumps(layout))
    subprocess.run(
        ["python", str(Path(__file__).resolve()), "--compose", str(i)], check=True
    )

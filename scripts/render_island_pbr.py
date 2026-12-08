"""Render the PBR proof from shipping glTF files. Run Blender once per plate group."""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
TMP = Path(tempfile.gettempdir()) / "island-pbr-proofs"
TMP.mkdir(exist_ok=True)
OUT = ROOT / "docs/media/textures-v2-review"
OUT.mkdir(exist_ok=True, parents=True)
NAMES = [
    "01_terrain_and_hotsprings_before_after",
    "02_pavilion_bridge_and_trees_detail",
    "03_foods_toys_wildlife_materials",
    "04_island_full_dressed_upgraded",
]
GROUPS = [
    (
        "Soil, water and weathered rock",
        [
            [
                ("before-river", "Nursery riverbank  /  8b0425de"),
                ("after-river", "Nursery riverbank  /  revised"),
            ],
            [
                ("before-spring", "Travertine shelves  /  8b0425de"),
                ("after-spring", "Travertine shelves  /  revised"),
            ],
            [
                ("before-rock", "Gorge wall  /  8b0425de"),
                ("after-rock", "Gorge wall  /  revised"),
            ],
        ],
    ),
    (
        "Timber, stone and living cover",
        [
            [
                ("pavilion", "Hearth Pavilion   ·   straw, weathered posts and coals"),
                ("bridge", "Bridge deck   ·   grain along the split timbers"),
            ],
            [
                ("shrine", "Lineage Shrine   ·   lichen and carved stone"),
                ("canopy", "Hearth Oak   ·   interior leaf and branch shade"),
            ],
            [("grass", "Nursery floor   ·   splayed grass, clover and turf")],
        ],
    ),
    (
        "Surface and light",
        [
            [
                ("dew_beetle", "Jade and bronze wing cases"),
                ("pond_frog", "Moist pond skin"),
                ("river_otter", "Water-slick coat"),
            ],
            [
                ("golden_peach", "Peach bloom"),
                ("stitched_ball", "Stitched leather"),
                ("woven_plush_doll", "Woven yarn"),
            ],
            [
                ("volcanic_emberstone", "Basalt and hot fissures"),
                ("camp_lantern", "Forged iron and amber glass"),
                ("fire", "Stone hearth and embers"),
            ],
        ],
    ),
]


def compose():
    from PIL import Image, ImageDraw, ImageFont

    for i, (title, rows) in enumerate(GROUPS):
        W = 2460
        pad = 38
        gap = 16
        top = 116

        def font(n, serif=False):
            return ImageFont.truetype("georgia.ttf" if serif else "segoeui.ttf", n)

        y = top
        tiles = []
        for row in rows:
            w = (W - pad * 2 - gap * (len(row) - 1)) // len(row)
            for j, (tag, label) in enumerate(row):
                im = Image.open(TMP / (tag + ".png")).convert("RGB")
                h = round(w * im.height / im.width)
                tiles.append(
                    (
                        pad + j * (w + gap),
                        y,
                        im.resize((w, h), Image.Resampling.LANCZOS),
                        label,
                    )
                )
            y += h + 64
        page = Image.new("RGB", (W, y + 10), (242, 237, 222))
        d = ImageDraw.Draw(page)
        ink = (46, 48, 39)
        d.text((pad, 21), title, font=font(57, True), fill=ink)
        for x, y, im, label in tiles:
            page.paste(im, (x, y))
            d.text((x + 2, y + im.height + 6), label, font=font(28), fill=ink)
        page.save(OUT / (NAMES[i] + ".png"))


if "--compose" in sys.argv:
    compose()
    raise SystemExit
import bpy
import numpy as np
import render_island_props as s
from mathutils import Vector

group = sys.argv[-1]
s.sc.cycles.samples = 12
s.sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.45
s.sun.energy = 2.9
s.sun.color = (1, 0.895, 0.76)
s.lamp.rotation_euler = Vector((0.65, 0.36, -0.59)).to_track_quat("-Z", "Y").to_euler()


def photo(tag, target, eye, span, size=(1180, 590)):
    s.shot(target, eye, span, TMP / (tag + ".png"), *size)


def height(h, x, z):
    f = (np.array([x, z]) + 450) * (len(h) - 1) / 900
    i, j = f.astype(int)
    u, v = f - [i, j]
    return float(
        h[j, i] * (1 - u) * (1 - v)
        + h[j + 1, i] * (1 - u) * v
        + h[j, i + 1] * u * (1 - v)
        + h[j + 1, i + 1] * u * v
    )


def object_photo(
    key, tag=None, eye=(0.38, -1, 0.32), factor=1.13, center=None, size=(1000, 690)
):
    s.clear()
    wild = ROOT / "crates/alife_game_app/assets/creatures/wildlife" / (key + ".glb")
    if wild.exists():
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(wild))
        ob = next(o for o in set(bpy.data.objects) - before if o.type == "MESH")
        s.instances.append(ob)
        bpy.context.view_layer.update()
        corners = np.asarray([tuple(ob.matrix_world @ Vector(v)) for v in ob.bound_box])
    else:
        _, lo, hi = s.load(key)
        s.place(key, 0, 0, 0)
        from itertools import product

        corners = np.asarray(list(product(*zip(lo, hi))))
    direction = Vector(eye).normalized()
    q = (-direction).to_track_quat("-Z", "Y")
    dims = np.ptp(corners @ np.array(q.to_matrix()), axis=0)
    span = max(dims[0], dims[1] * size[0] / size[1]) * factor
    photo(
        tag or key,
        center if center is not None else (corners.max(0) + corners.min(0)) / 2,
        eye,
        span,
        size,
    )


if group in ("before", "after"):
    if group == "before":
        s.A = (
            Path(tempfile.gettempdir())
            / "island-material-8b0425de03/crates/alife_game_app/assets/landscape/island-v2"
        )
    h = s.terrain(True)
    for tag, x, z, direction, span in [
        ("river", 23, 141, (0.65, -0.88, 0.65), 26),
        ("spring", 137, -182, (-0.43, -1, 0.61), 51),
        ("rock", -9, -143, (-0.64, -0.85, 0.55), 43),
    ]:
        photo(group + "-" + tag, (x, -z, height(h, x, z)), direction, span)
elif group in ("hero", "bridge"):
    h = s.terrain(True)
    rows = json.loads((s.A / "props-v2.json").read_text())
    targets = [
        ("v2-0004", "pavilion", (0.45, -1, 0.23), 10.5, 2.6),
        ("v2-0001", "bridge", (0.40, -1, 0.62), 15.5, 4.9),
        ("v2-0008", "shrine", (0.39, -1, 0.24), 6.4, 1.65),
        ("v2-0019", "canopy", (0.48, -1, 0.36), 15.0, 4.75),
    ]
    for ident, tag, d, span, dz in targets:
        if group == "bridge" and tag != "bridge":
            continue
        row = next(r for r in rows if r["id"] == ident)
        x, y, z = row["position"]
        selected = []
        for item in rows:
            px, py, pz = item["position"]
            if (px - x) ** 2 + (pz - z) ** 2 > 46**2:
                continue
            # Keep the portrait camera's near field clear. The subject, ground
            # and background dressing all use their shipping transforms.
            along = (px - x) * d[0] - (pz - z) * d[1]
            lateral = abs((px - x) * d[1] + (pz - z) * d[0])
            if item is not row and along > 2 and lateral < 8:
                continue
            s.place(
                item["kind"],
                px,
                -pz,
                py,
                item["scale"],
                item["yaw"],
                0,
                item.get("ground_normal"),
            )
            selected.append(s.instances[-1])
        photo(tag, (x, -z, y + dz), d, span, (1180, 680))
        for ob in selected:
            s.instances.remove(ob)
            bpy.data.objects.remove(ob, do_unlink=True)
    if group == "bridge":
        raise SystemExit(0)
    ob = next(o for o in s.instances if o.name.startswith("Groundcover_5_7_meadow"))
    p = np.array([tuple(v.co) for v in ob.data.vertices])
    cell = np.floor(p[:, :2] / 2).astype(int)
    good = (p[:, 0] > 47) & (p[:, 0] < 100) & (p[:, 1] < -182) & (p[:, 1] > -226)
    cells, counts = np.unique(cell[good], axis=0, return_counts=True)
    focus = p[(cell == cells[np.argmax(counts)]).all(1)].mean(0)
    photo("grass", focus, (0.2, -0.85, 0.65), 3.0, (2300, 610))
elif group == "study":
    backing = s.floor.data.materials[0]
    backing.use_nodes = True
    bs = backing.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (0.047, 0.066, 0.055, 1)
    bs.inputs["Roughness"].default_value = 0.93
    s.sun.energy = 1.65
    s.sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.29
    s.sc.view_settings.look = "AgX - Medium High Contrast"
    # Broad skylight plus a defined softbox creates readable dielectric highlights.
    light = bpy.data.lights.new("Studio reflection", "AREA")
    light.energy = 105
    light.shape = "RECTANGLE"
    light.size = 1.35
    light.size_y = 2.6
    ob = bpy.data.objects.new("Studio reflection", light)
    s.sc.collection.objects.link(ob)
    ob.location = (-1, -1, 2)
    ob.rotation_euler = (-ob.location).to_track_quat("-Z", "Y").to_euler()
    for key in (
        "dew_beetle",
        "pond_frog",
        "river_otter",
        "golden_peach",
        "stitched_ball",
        "woven_plush_doll",
    ):
        object_photo(key, eye=(-0.36, -1, 0.36), factor=1.05)
    s.sun.energy = 0.75
    light.energy = 65
    s.sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.18
    tree = bpy.data.node_groups.new("Emissive highlight preview", "CompositorNodeTree")
    tree.interface.new_socket(
        name="Image", in_out="OUTPUT", socket_type="NodeSocketColor"
    )
    output = tree.nodes.new("NodeGroupOutput")
    layer = tree.nodes.new("CompositorNodeRLayers")
    glow = tree.nodes.new("CompositorNodeGlare")
    glow.inputs["Type"].default_value = "Fog Glow"
    glow.inputs["Threshold"].default_value = 1.1
    glow.inputs["Strength"].default_value = 0.35
    glow.inputs["Size"].default_value = 0.25
    tree.links.new(layer.outputs["Image"], glow.inputs["Image"])
    tree.links.new(glow.outputs["Image"], output.inputs["Image"])
    s.sc.compositing_node_group = tree
    for key in ("volcanic_emberstone", "camp_lantern"):
        object_photo(key)
    s.clear()
    s.place("hearth_pavilion", 0, 0, 0)
    photo("fire", (0, 2.0, 0.8), (0.18, -1, 0.11), 3.1, (1000, 690))
elif group == "island":
    s.OUT = OUT
    s.NAMES = NAMES
    s.overview()

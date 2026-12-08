"""Blender field plates. All portraits and scale rows use the exported shipping geometry."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "docs/media/wildlife-v2-review"
TMP = Path(tempfile.gettempdir()) / "island-wildlife-plates"
HERE = ROOT / "crates/alife_game_app/assets/creatures"
STAGES = json.loads((HERE / "hearthling/life-stages.json").read_text())
PREY = "dew_beetle meadow_hopper tide_crab sun_butterfly pond_frog reed_dragonfly coastal_gull forest_songbird".split()
NEIGHBORS = "moss_tortoise moss_tortoise_tucked river_otter meadow_bunny bristle_boar wild_wasp_hive".split()
FILES = [
    "01_critters_and_indicators",
    "02_neighbors_and_hazards",
    "03_hearthling_lods_and_stages",
    "04_living_island_fauna_preview",
]
TITLES = [
    "Small wildlife of the island",
    "Neighbors of the outer trails",
    "The Hearthling across distance and age",
    "Encounters on the living island",
]
TMP.mkdir(exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def compose(index):
    from PIL import Image, ImageDraw, ImageFont

    rows = json.loads((TMP / f"layout-{index}.json").read_text())
    width = 2544
    margin = 44
    gutter = 20
    top = 132

    def font(size, serif=False):
        for f in (
            ["georgia.ttf", "DejaVuSerif.ttf"]
            if serif
            else ["segoeui.ttf", "DejaVuSans.ttf"]
        ):
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                pass
        return ImageFont.load_default(size)

    plates = []
    for row in rows:
        w = (width - 2 * margin - gutter * (len(row) - 1)) // len(row)
        ims = []
        for tag, label in row:
            im = Image.open(TMP / (tag + ".png")).convert("RGB")
            ims.append(
                (
                    im.resize(
                        (w, round(im.height * w / im.width)), Image.Resampling.LANCZOS
                    ),
                    label,
                )
            )
        plates.append(ims)
    h = top + margin + sum(row[0][0].height + 82 for row in plates)
    page = Image.new("RGB", (width, h), (247, 244, 233))
    draw = ImageDraw.Draw(page)
    draw.text((margin, 27), TITLES[index - 1], font=font(65, True), fill=(46, 53, 38))
    y = top
    for row in plates:
        x = margin
        for im, label in row:
            page.paste(im, (x, y))
            if isinstance(label, list):
                for text, frac in label:
                    draw.text(
                        (x + frac * im.width, y + im.height + 11),
                        text,
                        anchor="mt",
                        font=font(32, True),
                        fill=(61, 64, 46),
                    )
            else:
                draw.text(
                    (x + 4, y + im.height + 10),
                    label,
                    font=font(33, True),
                    fill=(61, 64, 46),
                )
            x += im.width + gutter
        y += row[0][0].height + 82
    page.save(OUT / (FILES[index - 1] + ".png"))


if "--compose" in sys.argv:
    compose(int(sys.argv[-1]))
    raise SystemExit

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
import render_island_props as studio

scene = studio.sc
scene.cycles.samples = 8
cache = {}
stage_height = {}


def snapshot(key):
    if key in cache:
        return cache[key]
    stage = key if key in STAGES["stages"] else "Adult"
    actor = key not in PREY + NEIGHBORS
    model = (
        (
            "hearthling_elder"
            if stage == "Elder"
            else key
            if key.startswith("hearthling_lod")
            else "hearthling"
        )
        if actor
        else key
    )
    path = HERE / ("hearthling" if actor else "wildlife") / (model + ".glb")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    obs = set(bpy.data.objects) - before
    if actor:
        rig = next(o for o in obs if o.type == "ARMATURE")
        rig.animation_data_clear()
        for bone in rig.pose.bones:
            bone.matrix_basis = Matrix.Identity(4)
        spec = STAGES["stages"][stage]
        rig.pose.bones["head"].scale = spec["head"]
        if "spine" in spec:
            rig.pose.bones["spine"].scale = spec["spine"]
        for side, sgn in (("L", 1), ("R", -1)):
            ear = rig.pose.bones["ear." + side]
            ear.scale = spec["ears"]
            ear.rotation_quaternion = Quaternion(
                (0, 0, 1), sgn * math.radians(spec["ear_roll_deg"])
            )
    bpy.context.view_layer.update()
    ob = next(
        o
        for o in obs
        if o.type == "MESH" and (not actor or o.name.startswith("Hearthling_Runtime"))
    )
    dep = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(
        ob.evaluated_get(dep), depsgraph=dep, preserve_all_data_layers=True
    )
    mesh.transform(ob.matrix_world)
    if actor:
        fac = (
            spec["scale"]
            * STAGES["adult_reference_height_m"]
            / STAGES["source_rest_height_m"]
        )
        mesh.transform(Matrix.Scale(fac, 4))
    pts = np.array([v.co[:] for v in mesh.vertices])
    if actor:
        stage_height[key] = round(float(np.ptp(pts[:, 2])), 4)
    mesh.transform(Matrix.Translation((0, 0, -pts[:, 2].min())))
    pts[:, 2] -= pts[:, 2].min()
    for o in obs:
        bpy.data.objects.remove(o, do_unlink=True)
    cache[key] = (mesh, pts)
    return cache[key]


def show(key, x, y, z, yaw=0):
    mesh, pts = snapshot(key)
    o = bpy.data.objects.new(key, mesh)
    scene.collection.objects.link(o)
    o.location = (x, y, z)
    o.rotation_euler.z = yaw
    studio.instances.append(o)
    c, s = math.cos(yaw), math.sin(yaw)
    return pts @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]


def label(key):
    return key.replace("_", " ").capitalize()


def photo(key):
    studio.clear()
    angle = {
        "tide_crab": 0.83,
        "sun_butterfly": 1.33,
        "reed_dragonfly": 0.94,
        "coastal_gull": 0.72,
        "river_otter": 0.40,
        "wild_wasp_hive": 0.0,
    }.get(key, 0.52)
    p = show(key, 0, 0, 0, angle)
    elev = {
        "sun_butterfly": 0.85,
        "reed_dragonfly": 1.35,
        "coastal_gull": 0.74,
        "tide_crab": 0.54,
        "moss_tortoise": 0.44,
        "moss_tortoise_tucked": 0.44,
    }.get(key, 0.31)
    target, span = frame(p, elev, 1.58)
    studio.shot(target, (0, -1, elev), span, TMP / (key + ".png"), 900, 570)
    return [key, label(key)]


def frame(points, elev, aspect, margin=1.12):
    up = Vector((0, elev, 1)).normalized()
    v = points @ np.array(up)
    h = points[:, 0]
    center = (points.min(0) + points.max(0)) * 0.5
    center += np.array(up) * ((v.min() + v.max()) * 0.5 - center @ np.array(up))
    return center, max(np.ptp(h), aspect * np.ptp(v)) * margin


def row(keys, tag, caption, elev=0.22):
    studio.clear()
    pts = []
    cursor = 0
    for key in keys:
        angle = (
            -0.22 if key in STAGES["stages"] or key.startswith("hearthling") else 0.51
        )
        p = show(key, 0, 0, 0, angle)
        ob = studio.instances[-1]
        dx = cursor - p[:, 0].min()
        ob.location.x = dx
        p[:, 0] += dx
        pts.append(p)
        cursor = p[:, 0].max() + (0.19 if tag.startswith("scale") else 0.18)
    p = np.concatenate(pts)
    aspect = 3.9 if tag.startswith("scale") else 3.4
    focus, span = frame(p, elev, aspect, 1.06)
    if "--captions-only" not in sys.argv and (
        tag == "distance" or "--distance-only" not in sys.argv
    ):
        studio.shot(
            focus, (0, -1, elev), span, TMP / (tag + ".png"), 2460, round(2460 / aspect)
        )
    if tag in ("age", "distance"):
        labels = (
            [f"{key}   {stage_height[key]:.2f} m" for key in keys]
            if tag == "age"
            else [
                f"LOD{i}   ·   {len(snapshot(key)[0].polygons):,} triangles"
                for i, key in enumerate(keys)
            ]
        )
        caption = [
            [
                label,
                float(
                    0.5
                    + ((points[:, 0].max() + points[:, 0].min()) * 0.5 - focus[0])
                    / span
                ),
            ]
            for label, points in zip(labels, pts)
        ]
    return [[tag, caption]]


def stage_proof():
    rows = [
        row(
            ["Adult", "hearthling_lod1", "hearthling_lod2"],
            "distance",
            "",
        ),
        row(
            list(STAGES["stages"]),
            "age",
            "",
        ),
    ]
    pair = []
    for key in ("Adult", "Elder"):
        studio.clear()
        show(key, 0, 0, 0, -0.16)
        tag = "coat-" + key
        if "--captions-only" not in sys.argv and (
            tag == "distance" or "--distance-only" not in sys.argv
        ):
            studio.shot(
                (0, -0.07, 0.785), (0, -1, 0.12), 0.83, TMP / (tag + ".png"), 1050, 595
            )
        pair.append([tag, key + " coat"])
    rows.append(pair)
    print("STAGE_HEIGHTS", json.dumps(stage_height), flush=True)
    return rows


def island():
    studio.clear()
    h = studio.terrain(True)
    before_ocean = set(bpy.data.objects)
    studio.ocean(h)
    studio.instances.extend(set(bpy.data.objects) - before_ocean)
    rows = json.loads((studio.A / "props-v2.json").read_text())
    locations = [(-244.5, 1.1), (287.05, 54.3), (-208.0, -167.05)]
    for item in rows:
        x, y, z = item["position"]
        dist = min(math.hypot(X - x, Z - z) for X, Z in locations)
        if dist > 85:
            continue
        studio.place(
            item["kind"],
            x,
            -z,
            y,
            item["scale"],
            item["yaw"],
            0 if dist < 11 else 1,
            item.get("ground_normal"),
        )
    scene.cycles.samples = 10

    def height(x, z):
        j, i = (np.array([x, z]) + 450) * (len(h) - 1) / 900
        c, r = int(j), int(i)
        u, v = j - c, i - r
        if u < v:
            return (1 - v) * h[r, c] + (v - u) * h[r + 1, c] + u * h[r + 1, c + 1]
        return (1 - u) * h[r, c] + (u - v) * h[r, c + 1] + v * h[r + 1, c + 1]

    ground_chunks = [
        o for o in studio.instances if o.type == "MESH" and o.name.endswith("_L0")
    ]

    def put(name, x, z, yaw=0, rise=0):
        # Seat against the visible upper terrain triangles at the review location.
        ground = height(x, z)
        for terrain in ground_chunks:
            inv = terrain.matrix_world.inverted()
            hit, point, normal, _ = terrain.ray_cast(
                inv @ Vector((x, -z, 220)), inv.to_3x3() @ Vector((0, 0, -1))
            )
            if hit:
                ground = (terrain.matrix_world @ point).z
                break
        show(name, x, -z, ground + rise, yaw)

    def capture(tag, label, x, z, v, span, alt):
        # Place the camera physically inside the clearing to avoid a foreground tree
        # intercepting a close orthographic study from the far side of the forest.
        target = Vector((x, -z, float(height(x, z)) + alt))
        cam = studio.camera
        d = Vector(v).normalized()
        cam.data.type = "PERSP"
        cam.data.lens = 43
        cam.location = target + d * span * 1.23
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        scene.render.resolution_x = 2460
        scene.render.resolution_y = 900
        scene.render.filepath = str(TMP / (tag + ".png"))
        bpy.ops.render.render(write_still=True)
        return [[tag, label]]

    x, z = locations[0]
    put("Child", x - 0.89, z + 0.06, -0.44)
    put("meadow_bunny", x + 0.15, z + 0.37, 0.40)
    put("moss_tortoise", x + 1.02, z + 0.21, 0.31)
    put("sun_butterfly", x - 0.33, z + 0.09, 0.34, 0.83)
    plates = [
        capture(
            "meadow",
            "Sunlit Meadow  ·  A young Hearthling, butterfly, bunny and grazing tortoise",
            x,
            z,
            (0.06, -1, 0.29),
            4.1,
            0.45,
        )
    ]
    x, z = locations[1]
    put("Adult", x - 1.03, z + 0.13, 2.9)
    put("river_otter", x + 0.39, z + 0.13, -0.52)
    put("reed_dragonfly", x + 0.65, z - 0.27, 0.38, 0.72)
    plates.append(
        capture(
            "marsh",
            "East Reed Marsh  ·  An otter and a hovering reed dragonfly",
            x,
            z,
            (0.21, 1, 0.22),
            4.65,
            0.48,
        )
    )
    x, z = locations[2]
    put("bristle_boar", x + 0.52, z, 0.13)
    put("forest_songbird", x - 0.63, z - 0.04, -0.34)
    plates.append(
        capture(
            "pines",
            "West Pine Highlands  ·  A bristle-boar in its pine clearing",
            x,
            z,
            (-0.28, -1, 0.23),
            4.50,
            0.59,
        )
    )
    studio.clear()
    studio.floor.hide_render = False
    scene.cycles.samples = 8
    return plates


def render(index):
    if index == 4:
        layout = island()
    elif index == 3:
        layout = stage_proof()
    else:
        group = PREY if index == 1 else NEIGHBORS
        cols = 4 if index == 1 else 3
        layout = [
            row(
                ["Adult", *group],
                f"scale{index}",
                "World scale  ·  Adult Hearthling reference at 1.00 m. Flying animals shown at the ground datum",
            )
        ]
        for i in range(0, len(group), cols):
            layout.append([photo(k) for k in group[i : i + cols]])
    (TMP / f"layout-{index}.json").write_text(json.dumps(layout))
    subprocess.run(
        ["python", str(Path(__file__).resolve()), "--compose", str(index)], check=True
    )


for index in (
    [
        int(x)
        for x in sys.argv[sys.argv.index("--") + 1 :]
        if x not in ("--captions-only", "--distance-only")
    ]
    if "--" in sys.argv
    else range(1, 5)
):
    render(index)

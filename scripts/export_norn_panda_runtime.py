"""Export symmetric, optimized Norn Panda runtime assets + LODs + groom maps for A-Life.

Reads `D:/Norn Panda Studio/Norn Panda - game rig.blend` read-only and writes:
  - crates/alife_game_app/assets/creatures/hearthling/groom/*.png (shared 2048^2 / 1024^2 maps)
  - crates/alife_game_app/assets/creatures/hearthling/hearthling.glb (LOD0, 7 merged prims, 103 joints)
  - crates/alife_game_app/assets/creatures/hearthling/hearthling_elder.glb (LOD0 Elder)
  - crates/alife_game_app/assets/creatures/hearthling/hearthling_lod1.glb (~2.8k tris, 42 core joints)
  - crates/alife_game_app/assets/creatures/hearthling/hearthling_lod2.glb (~850 tris, 42 core joints)
  - crates/alife_game_app/assets/creatures/hearthling/life-stages.json
  - crates/alife_game_app/assets/ui/kinship/cameo.png (256x256 RGBA portrait)
  - target/artifacts/norn-panda-prep/proof_*.png (visual verification sheets)
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

STUDIO_ROOT = Path(r"D:\Norn Panda Studio")
STUDIO_WORK = STUDIO_ROOT / "work"
STUDIO_RIG = STUDIO_WORK / "rig"
STUDIO_TEX = STUDIO_RIG / "textures"

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "crates/alife_game_app/assets/creatures/hearthling"
GROOM_DIR = OUT_DIR / "groom"
CAMEO_PATH = REPO_ROOT / "assets/ui/kinship/cameo.png"
PROOF_DIR = REPO_ROOT / "target/artifacts/norn-panda-prep"

sys.path.insert(0, str(STUDIO_WORK))
import performance_library as pl  # noqa: E402

# Blender (+X right, -Y forward, +Z up) -> glTF (+X right, +Y up, +Z forward)
C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype="f4")
C4 = np.eye(4, dtype="f8")
C4[:3, :3] = C

CURATED_CLIPS = [
    ("Idle", "Easy breathing", 96, True),
    ("Idle", "Look around", 96, True),
    ("Idle", "Sit idle", 80, True),
    ("Idle", "Sleep curled", 96, True),
    ("Travel", "Walk", 28, True),
    ("Travel", "Run", 18, True),
    ("Travel", "Carry walk", 34, True),
    ("Travel", "Swim freestyle", 42, True),
    ("Interaction", "Eat and chew", 96, False),
    ("Interaction", "Drink", 88, False),
    ("Interaction", "Grab right", 42, False),
    ("Interaction", "Pick up with both paws", 72, False),
    ("Interaction", "Sniff", 52, False),
    ("Gesture", "Wave right", 64, False),
    ("Gesture", "Celebrate", 72, False),
    ("Movement", "Full-body stretch", 72, False),
    ("Emotion", "Joy", 72, True),
    ("Emotion", "Curiosity", 72, True),
    ("Emotion", "Affection", 72, True),
    ("Emotion", "Fear", 72, True),
    ("Emotion", "Sadness", 72, True),
    ("Emotion", "Fatigue", 72, True),
    ("Emotion", "Anger", 72, True),
    ("Emotion", "Disgust", 72, True),
]

SCALED_INHERITED_BONES = ("Head", "Ear.L", "Ear.R", "Spine", "Tail.01", "Palm.L", "Palm.R")
TRANSLATED_BONES = {
    "Eye.L", "Eye.R", "Root", "Pelvis", "Clavicle.L", "Clavicle.R",
    "Cheek.L", "Cheek.R", "Lip.L", "Lip.R", "Brow.L", "Brow.R", "Muzzle",
}


def build_symmetric_bone_defs():
    """Build symmetric 63-bone body skeleton mirroring the clean relaxed left arm onto the right."""
    B = {}

    def bone(n, p, h, t, g="Body", deform=True):
        B[n] = (p, tuple(h), tuple(t), g, deform)
        return n

    def chain(nms, pts, parent, group):
        for k, n in enumerate(nms):
            parent = bone(n, parent, pts[k], pts[k + 1], group)

    bone("Root", None, (0, 0, 0), (0, 0, 0.09), "Body", False)
    chain(
        ["Pelvis", "Spine", "Chest", "Neck", "Head"],
        [(0, 0, 0.245), (0, -0.009, 0.332), (0, -0.015, 0.424), (0, -0.012, 0.514), (0, -0.003, 0.606), (0, 0.008, 0.873)],
        "Root",
        "Body",
    )
    bone("Jaw", "Head", (0, -0.122, 0.662), (0, -0.207, 0.57), "Face")
    bone("Muzzle", "Head", (0, -0.17, 0.651), (0, -0.238, 0.66), "Face")

    for sd, sg in [("L", 1), ("R", -1)]:
        def sym(x, y, z):
            return (sg * x, y, z)

        chain(
            ["Thigh." + sd, "Shin." + sd, "Foot." + sd, "Toe." + sd],
            [sym(0.119, 0, 0.267), sym(0.134, -0.036, 0.161), sym(0.136, -0.002, 0.059), sym(0.141, -0.096, 0.027), sym(0.143, -0.143, 0.021)],
            "Pelvis",
            "Legs",
        )
        # Mirror the clean Relaxed forepaw arm onto both sides so right arm never pinches!
        top = sym(0.145, -0.015, 0.499)
        elbow = sym(0.201, -0.036, 0.408)
        wrist = sym(0.165, -0.130, 0.352)
        palm = sym(0.128, -0.157, 0.309)
        chain(["Clavicle." + sd, "UpperArm." + sd, "Forearm." + sd, "Palm." + sd], [sym(0.028, -0.012, 0.485), top, elbow, wrist, palm], "Chest", "Arms")
        digits = [
            (sym(0.122, -0.130, 0.364), sym(0.066, -0.147, 0.342)),
            (sym(0.100, -0.158, 0.325), sym(0.052, -0.166, 0.305)),
            (sym(0.121, -0.163, 0.305), sym(0.077, -0.176, 0.264)),
            (sym(0.156, -0.156, 0.307), sym(0.141, -0.171, 0.258)),
        ]
        for label, (start, end) in zip(("Thumb", "Index", "Middle", "Outer"), digits):
            mid = tuple(0.46 * a + 0.54 * b for a, b in zip(start, end))
            chain([label + ".01." + sd, label + ".02." + sd], [start, mid, end], "Palm." + sd, "Digits")
        bone("Grip." + sd, "Palm." + sd, palm, (palm[0], palm[1] - 0.032, palm[2]), "Attachments", False)
        chain(["Ear." + sd, "EarTip." + sd], [sym(0.160, 0.028, 0.806), sym(0.235, 0.072, 0.892), sym(0.304, 0.116, 0.989)], "Head", "Ears")
        bone("Brow." + sd, "Head", sym(0.083, -0.13, 0.774), sym(0.106, -0.14, 0.805), "Face")
        bone("Cheek." + sd, "Head", sym(0.098, -0.135, 0.654), sym(0.151, -0.116, 0.669), "Face")
        bone("Lip." + sd, "Head", sym(0.040, -0.192, 0.627), sym(0.070, -0.188, 0.621), "Face")
        bone("Eye." + sd, "Head", sym(0.0866, -0.133, 0.7264), sym(0.0866, -0.171, 0.7264), "Face")
        bone("Blink." + sd, "Head", sym(0.112, -0.197, 0.772), sym(0.112, -0.197, 0.794), "Face controls", False)

    chain(
        ["Tail.01", "Tail.02", "Tail.03", "Tail.04", "Tail.05", "Tail.06"],
        [(0.072, 0.080, 0.242), (0.145, 0.155, 0.190), (0.230, 0.229, 0.212), (0.271, 0.280, 0.295), (0.256, 0.254, 0.407), (0.270, 0.260, 0.495), (0.337, 0.343, 0.596)],
        "Pelvis",
        "Tail",
    )
    bone("Mouth socket", "Head", (0, -0.214, 0.604), (0, -0.242, 0.604), "Attachments", False)
    return B, list(B.keys())


def swap_side(name: str) -> str:
    if name.endswith(".L"):
        return name[:-2] + ".R"
    if name.endswith(".R"):
        return name[:-2] + ".L"
    return name


def mirror_right_arm_in_blender(rig, B):
    """Symmetrize right-arm bones, right-arm mesh, and right-arm Fur cards across X=0."""
    # 1. Clear active action & reset pose so edits happen cleanly in rest space
    if rig.animation_data:
        rig.animation_data.action = None
    for pb in rig.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # 2. Update right-arm bone head/tail/roll in Edit Mode to exact mirror of left arm
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = rig.data.edit_bones
    right_arm_bones = ["Clavicle.R", "UpperArm.R", "Forearm.R", "Palm.R", "Grip.R"] + [
        f"{d}.{n}.R" for d in ("Thumb", "Index", "Middle", "Outer") for n in ("01", "02")
    ]
    for bn in right_arm_bones:
        _, h, t, _, _ = B[bn]
        eb = ebones[bn]
        eb.use_connect = False
        eb.head = Vector(h)
        eb.tail = Vector(t)
        # Mirror roll from left counterpart
        lb = ebones[swap_side(bn)]
        eb.roll = -lb.roll
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # 3. Replace 'Raised forepaw' mesh & weights with exact X-mirror of 'Relaxed forepaw'
    src = bpy.data.objects["Relaxed forepaw"]
    dst = bpy.data.objects["Raised forepaw"]
    sm = src.data
    sm.calc_loop_triangles()

    verts = np.empty((len(sm.vertices), 3), "f4")
    sm.vertices.foreach_get("co", verts.ravel())
    verts[:, 0] = -verts[:, 0]

    # Build polygons with reversed winding so outward normals stay positive after X mirror
    faces = []
    loop_remap = []
    for poly in sm.polygons:
        ls = list(poly.loop_indices)
        ls_rev = list(reversed(ls))
        faces.append([sm.loops[i].vertex_index for i in ls_rev])
        loop_remap.extend(ls_rev)

    nm = bpy.data.meshes.new("Symmetric right forepaw")
    nm.from_pydata(verts.tolist(), [], faces)
    nm.polygons.foreach_set("use_smooth", np.ones(len(nm.polygons), bool))
    if sm.uv_layers:
        suv = np.empty((len(sm.loops), 2), "f4")
        sm.uv_layers.active.uv.foreach_get("vector", suv.ravel())
        uv_layer = nm.uv_layers.new(name=sm.uv_layers.active.name)
        uv_layer.uv.foreach_set("vector", np.ascontiguousarray(suv[loop_remap], "f4").ravel())
    nm.update()

    # Preserve material assignment
    old_mats = list(dst.data.materials)
    dst.data = nm
    for m in old_mats:
        dst.data.materials.append(m)

    # Copy vertex groups with .L <-> .R swapped
    dst.vertex_groups.clear()
    src_gnames = {g.index: g.name for g in src.vertex_groups}
    dst_groups = {}
    for v in sm.vertices:
        for g in v.groups:
            if g.weight <= 1e-6:
                continue
            gn = swap_side(src_gnames[g.group])
            if gn not in dst_groups:
                dst_groups[gn] = dst.vertex_groups.new(name=gn)
            dst_groups[gn].add([v.index], g.weight, "REPLACE")

    # 4. Symmetrize right-arm Fur cards by replacing R-arm cards with mirrored L-arm cards
    fc = bpy.data.objects["Fur cards"]
    fm = fc.data
    fm.calc_loop_triangles()
    vgn = {g.index: g.name for g in fc.vertex_groups}
    r_arm = set(right_arm_bones)
    l_arm = {swap_side(n) for n in right_arm_bones}

    n_verts = len(fm.vertices)
    pos = np.empty((n_verts, 3), "f4")
    fm.vertices.foreach_get("co", pos.ravel())

    col_attr = fm.color_attributes["Fiber pigment"]
    vcol = np.empty((n_verts, 4), "f4")
    col_attr.data.foreach_get("color", vcol.ravel())

    # Extract per-vertex weights and custom loop normals
    v_weights = []
    v_is_r = np.zeros(n_verts, bool)
    v_is_l = np.zeros(n_verts, bool)
    for i, v in enumerate(fm.vertices):
        ws = [(vgn[g.group], g.weight) for g in v.groups if g.weight > 1e-6]
        v_weights.append(ws)
        rw = sum(w for n, w in ws if n in r_arm)
        lw = sum(w for n, w in ws if n in l_arm)
        v_is_r[i] = rw > 0.25
        v_is_l[i] = lw > 0.25

    uv_all = np.empty((len(fm.loops), 2), "f4")
    fm.uv_layers.active.uv.foreach_get("vector", uv_all.ravel())
    cn_all = np.empty((len(fm.loops), 3), "f4")
    fm.corner_normals.foreach_get("vector", cn_all.ravel())

    keep_polys = []
    l_arm_polys = []
    for poly in fm.polygons:
        vids = [fm.loops[li].vertex_index for li in poly.loop_indices]
        if any(v_is_r[vi] for vi in vids):
            continue
        keep_polys.append(poly)
        if any(v_is_l[vi] for vi in vids):
            l_arm_polys.append(poly)

    # Rebuild Fur cards mesh: all kept non-R-arm polygons + mirrored L-arm polygons
    new_verts = []
    new_vcol = []
    new_weights = []
    old_to_new = {}

    def get_kept_v(old_vi):
        if old_vi not in old_to_new:
            old_to_new[old_vi] = len(new_verts)
            new_verts.append(pos[old_vi].copy())
            new_vcol.append(vcol[old_vi].copy())
            new_weights.append(v_weights[old_vi])
        return old_to_new[old_vi]

    new_faces = []
    new_loop_uvs = []
    new_loop_norms = []

    for poly in keep_polys:
        ls = list(poly.loop_indices)
        new_faces.append([get_kept_v(fm.loops[li].vertex_index) for li in ls])
        for li in ls:
            new_loop_uvs.append(uv_all[li].copy())
            new_loop_norms.append(cn_all[li].copy())

    l_to_mirrored = {}

    def get_mirrored_v(old_vi):
        if old_vi not in l_to_mirrored:
            l_to_mirrored[old_vi] = len(new_verts)
            p = pos[old_vi].copy()
            p[0] = -p[0]
            new_verts.append(p)
            new_vcol.append(vcol[old_vi].copy())
            new_weights.append([(swap_side(n), w) for n, w in v_weights[old_vi]])
        return l_to_mirrored[old_vi]

    for poly in l_arm_polys:
        ls = list(reversed(list(poly.loop_indices)))
        new_faces.append([get_mirrored_v(fm.loops[li].vertex_index) for li in ls])
        for li in ls:
            new_loop_uvs.append(uv_all[li].copy())
            nn = cn_all[li].copy()
            nn[0] = -nn[0]
            new_loop_norms.append(nn)

    nfm = bpy.data.meshes.new("Layered groom strips symmetric")
    nfm.from_pydata([v.tolist() for v in new_verts], [], new_faces)
    nfm.polygons.foreach_set("use_smooth", np.ones(len(nfm.polygons), bool))
    uv_l = nfm.uv_layers.new(name="Groom atlas")
    uv_l.uv.foreach_set("vector", np.asarray(new_loop_uvs, "f4").ravel())
    att = nfm.color_attributes.new(name="Fiber pigment", type="BYTE_COLOR", domain="POINT")
    att.data.foreach_set("color", np.asarray(new_vcol, "f4").ravel())
    nfm.normals_split_custom_set(np.asarray(new_loop_norms, "f4").tolist())
    nfm.update()

    fc_mats = list(fc.data.materials)
    fc.data = nfm
    for m in fc_mats:
        fc.data.materials.append(m)

    fc.vertex_groups.clear()
    fc_groups = {}
    for vi, ws in enumerate(new_weights):
        for gn, w in ws:
            if gn not in fc_groups:
                fc_groups[gn] = fc.vertex_groups.new(name=gn)
            fc_groups[gn].add([vi], w, "REPLACE")

    print(
        f"SYMMETRIZED right arm: Raised forepaw={len(nm.vertices)}v, Fur cards={len(nfm.vertices)}v "
        f"(kept {len(keep_polys)} + mirrored {len(l_arm_polys)} arm card quads)",
        flush=True,
    )


def load_image_rgba(path: Path) -> np.ndarray:
    im = bpy.data.images.load(str(path), check_existing=False)
    w, h = im.size
    px = np.empty(w * h * 4, "f4")
    im.pixels.foreach_get(px)
    bpy.data.images.remove(im)
    # Blender stores bottom-to-top rows (v=0 at row 0), flip to top-to-bottom for math clarity
    return px.reshape(h, w, 4)[::-1].copy()


def save_image_rgba(path: Path, arr_top_down: np.ndarray, is_srgb: bool = True):
    h, w, c = arr_top_down.shape
    if c == 3:
        rgba = np.ones((h, w, 4), "f4")
        rgba[:, :, :3] = arr_top_down
    else:
        rgba = arr_top_down.astype("f4", copy=False)
    rgba = np.clip(rgba, 0.0, 1.0)
    im = bpy.data.images.new(name=path.stem, width=w, height=h, alpha=(c == 4), float_buffer=False)
    im.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    im.pixels.foreach_set(rgba[::-1].ravel())
    im.filepath_raw = str(path)
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def downsample_2x(img: np.ndarray) -> np.ndarray:
    """Clean 2x box/area downsample (4096->2048)."""
    h, w, c = img.shape
    return img.reshape(h // 2, 2, w // 2, 2, c).mean(axis=(1, 3)).astype("f4")


def rasterize_triangles_uv(size: int, uvs: np.ndarray, tri_idx: np.ndarray, vert_vals: np.ndarray, bg: np.ndarray):
    """Vectorized barycentric UV rasterizer with 4-pixel dilation for seam-free mipmaps."""
    out = np.broadcast_to(np.asarray(bg, "f4"), (size, size, len(bg))).copy()
    mask = np.zeros((size, size), bool)
    u_px = uvs[:, 0] * (size - 1)
    v_px = (1.0 - uvs[:, 1]) * (size - 1)  # top-down y
    for t in tri_idx:
        i0, i1, i2 = int(t[0]), int(t[1]), int(t[2])
        x0, y0 = u_px[i0], v_px[i0]
        x1, y1 = u_px[i1], v_px[i1]
        x2, y2 = u_px[i2], v_px[i2]
        minx = max(0, int(math.floor(min(x0, x1, x2))))
        maxx = min(size - 1, int(math.ceil(max(x0, x1, x2))))
        miny = max(0, int(math.floor(min(y0, y1, y2))))
        maxy = min(size - 1, int(math.ceil(max(y0, y1, y2))))
        if maxx < minx or maxy < miny:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        xs = np.arange(minx, maxx + 1, dtype="f4")[None, :]
        ys = np.arange(miny, maxy + 1, dtype="f4")[:, None]
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not inside.any():
            continue
        v0, v1, v2 = vert_vals[i0], vert_vals[i1], vert_vals[i2]
        sub_out = out[miny : maxy + 1, minx : maxx + 1]
        sub_mask = mask[miny : maxy + 1, minx : maxx + 1]
        vals = w0[..., None] * v0 + w1[..., None] * v1 + w2[..., None] * v2
        sub_out[inside] = vals[inside]
        sub_mask[inside] = True
    # 5-iteration nearest neighbor dilation so mipmaps never bleed background across UV seams
    for _ in range(5):
        empty = ~mask
        if not empty.any():
            break
        filled = mask.copy()
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted_m = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            shifted_o = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            take = empty & shifted_m & (~filled)
            if take.any():
                out[take] = shifted_o[take]
                filled[take] = True
        mask = filled
    return out, mask


def paint_clean_eyes_and_bake_maps():
    """Generate all 8 optimized external groom textures in GROOM_DIR."""
    GROOM_DIR.mkdir(parents=True, exist_ok=True)
    PROOF_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Coat color (4096 -> 2048), Tangent normal (2048), Ambient occlusion (2048)
    albedo_4k = load_image_rgba(STUDIO_TEX / "Coat color.png")
    albedo = downsample_2x(albedo_4k)[:, :, :3]
    normal_map = load_image_rgba(STUDIO_TEX / "Tangent normal.png")[:, :, :3]
    ao_map = load_image_rgba(STUDIO_TEX / "Ambient occlusion.png")[:, :, 0]
    size = 2048

    # 2. Paint clean, dynamic-ready amber iris + espresso pupil + warm sclera onto Cornea.L/R UVs
    #    ZERO baked white catchlight dots, ZERO purple studio cast!
    eye_rgb = albedo.copy()
    for eye_name, cx in [("Cornea.L", 0.0865), ("Cornea.R", -0.0865)]:
        o = bpy.data.objects[eye_name]
        m = o.data
        m.calc_loop_triangles()
        pos = np.empty((len(m.vertices), 3), "f4")
        m.vertices.foreach_get("co", pos.ravel())
        center = pos.mean(0)
        # Bake vertex directions onto 2048 UV space (smooth per-pixel interpolation via barycentrics)
        lvid = np.empty(len(m.loops), "i4")
        m.loops.foreach_get("vertex_index", lvid)
        luvs = np.empty((len(m.loops), 2), "f4")
        m.uv_layers.active.uv.foreach_get("vector", luvs.ravel())
        ltris = np.empty((len(m.loop_triangles), 3), "i4")
        m.loop_triangles.foreach_get("loops", ltris.ravel())

        # Rasterize eye-local 3D offset vector (px, py, pz) into UV space so iris rings are pixel-sharp!
        rel = pos[lvid] - center[None, :]
        rel /= np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
        dir_img, eye_mask = rasterize_triangles_uv(size, luvs, ltris, rel, bg=[0.0, 1.0, 0.0])

        # Compute angular distance from forward (-Y) optical axis
        d = dir_img[eye_mask]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        gaze = np.array([0.0, -1.0, 0.0], dtype="f4")
        cos_a = np.clip((d * gaze[None, :]).sum(axis=1), -1.0, 1.0)
        theta = np.arccos(cos_a)  # radians from optical axis
        ang = np.arctan2(d[:, 2], d[:, 0])

        # Big soulful Norn-Panda eye matching reference proportions (~82% aperture fill)
        pupil_r = 0.48
        iris_r = 0.80
        # Radial iris striations
        fibers = 0.5 + 0.5 * (
            0.55 * np.sin(ang * 28.0 + 0.4 * np.sin(theta * 24.0))
            + 0.30 * np.cos(ang * 51.0 - 0.8)
            + 0.15 * np.sin(ang * 83.0 + theta * 14.0)
        )
        # Warm lower-iris crescent + soft upper-lid ambient shadow
        lower_glow = np.clip(0.55 - d[:, 2] * 1.15, 0.0, 1.0)
        upper_shade = np.clip(1.0 - np.clip(d[:, 2] * 1.45 - 0.05, 0.0, 0.62), 0.38, 1.0)

        t_iris = np.clip((theta - pupil_r) / max(iris_r - pupil_r, 1e-4), 0.0, 1.0)
        # Rich honey-amber & chestnut iris -> dark espresso limbal ring
        iris_dark = np.array([0.13, 0.055, 0.020], "f4")
        iris_mid = np.array([0.56, 0.28, 0.072], "f4")
        iris_gold = np.array([0.82, 0.49, 0.14], "f4")
        iris_col = (
            iris_dark[None, :] * (1.0 - np.sin(t_iris * math.pi)[:, None])
            + (iris_mid[None, :] * (1.0 - lower_glow[:, None] * 0.62) + iris_gold[None, :] * (lower_glow[:, None] * 0.62))
            * np.sin(t_iris * math.pi)[:, None]
        )
        iris_col *= (0.84 + 0.32 * fibers[:, None]) * upper_shade[:, None]
        # Crisp dark limbal ring at outer iris rim
        limbal = np.clip((t_iris - 0.74) / 0.26, 0.0, 1.0) ** 1.4
        iris_col = iris_col * (1.0 - 0.80 * limbal[:, None]) + np.array([0.045, 0.024, 0.014], "f4")[None, :] * (0.80 * limbal[:, None])

        # Deep glossy espresso-black pupil
        pupil_col = np.array([0.020, 0.015, 0.013], "f4")[None, :]

        # Soft warm sclera shaded smoothly toward corners and upper lid
        sclera_base = np.array([0.86, 0.80, 0.75], "f4")
        sclera_edge = np.array([0.46, 0.34, 0.31], "f4")
        sclera_t = np.clip((theta - iris_r) / 0.40, 0.0, 1.0)
        sclera_col = (sclera_base[None, :] * (1.0 - 0.48 * sclera_t[:, None]) + sclera_edge[None, :] * (0.48 * sclera_t[:, None])) * (0.64 + 0.36 * upper_shade[:, None])

        p_to_i = np.clip((theta - (pupil_r - 0.025)) / 0.050, 0.0, 1.0)
        p_to_i = p_to_i * p_to_i * (3.0 - 2.0 * p_to_i)
        i_to_s = np.clip((theta - (iris_r - 0.028)) / 0.056, 0.0, 1.0)
        i_to_s = i_to_s * i_to_s * (3.0 - 2.0 * i_to_s)

        col = pupil_col * (1.0 - p_to_i[:, None]) + iris_col * p_to_i[:, None]
        col = col * (1.0 - i_to_s[:, None]) + sclera_col * i_to_s[:, None]
        eye_rgb[eye_mask] = np.clip(col, 0.0, 1.0)

    albedo = eye_rgb
    # Save eye comparison crop for visual review
    save_image_rgba(PROOF_DIR / "proof_04_eyes_after.png", albedo[int(size * 0.75) :, int(size * 0.50) : int(size * 0.75)], is_srgb=True)

    # 3. Bake 3D-driven maps across all body meshes:
    #    - elder silvering mask
    #    - fur-flow.png (RG = UV tangent flow, B = coat coverage)
    #    - ear-sss.png (R = inner pinna thinness, G = fur length, B = clump noise)
    #    - roughness channel for roughness-ao.png
    col_objs = [o for o in bpy.data.collections["Game • retopology"].objects if o.name not in ("Fur cards", "Mystacial whiskers")]
    all_uvs = []
    all_tris = []
    all_flow = []
    all_sss = []
    all_elder = []
    all_rough = []
    loop_offset = 0

    for o in col_objs:
        name = o.name
        m = o.data
        m.calc_loop_triangles()
        if not m.uv_layers:
            continue
        m.calc_tangents(uvmap=m.uv_layers.active.name)
        n_loops = len(m.loops)
        lvid = np.empty(n_loops, "i4")
        m.loops.foreach_get("vertex_index", lvid)
        luvs = np.empty((n_loops, 2), "f4")
        m.uv_layers.active.uv.foreach_get("vector", luvs.ravel())
        ltris = np.empty((len(m.loop_triangles), 3), "i4")
        m.loop_triangles.foreach_get("loops", ltris.ravel())
        pos = np.empty((len(m.vertices), 3), "f4")
        m.vertices.foreach_get("co", pos.ravel())
        vnorm = np.empty((len(m.vertices), 3), "f4")
        m.vertices.foreach_get("normal", vnorm.ravel())
        ltan = np.empty((n_loops, 3), "f4")
        m.loops.foreach_get("tangent", ltan.ravel())
        lbsign = np.empty(n_loops, "f4")
        m.loops.foreach_get("bitangent_sign", lbsign)

        lp = pos[lvid]
        ln = vnorm[lvid]
        ln /= np.maximum(np.linalg.norm(ln, axis=1, keepdims=True), 1e-6)
        # Reconstruct bitangent in Blender space
        lbt = np.cross(ln, ltan) * lbsign[:, None]

        # Natural 3D hair growth direction: downward (-Z) + swept slightly back (+Y) + outward along ruff/tail
        flow3 = np.zeros_like(lp)
        flow3[:, 2] = -0.82
        flow3[:, 1] = 0.45
        if name == "Brush tail":
            # Flow down and along tail tip
            flow3[:, 0] = 0.45
            flow3[:, 1] = 0.65
            flow3[:, 2] = 0.35
        elif name in ("Crown and lion ruff", "Facial mask", "Whisker cushions"):
            # Radial outward sweep from nose/muzzle center (0, -0.22, 0.68)
            rad = lp - np.array([0.0, -0.22, 0.68], "f4")[None, :]
            rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-6)
            flow3 = rad * 0.72 + np.array([0.0, 0.25, -0.55], "f4")[None, :]
        elif name.startswith("Pinna"):
            # Outward toward ear tip
            sg = 1.0 if name.endswith(".L") else -1.0
            flow3 = np.broadcast_to(np.array([sg * 0.55, 0.35, 0.75], "f4"), lp.shape).copy()

        # Project flow3 onto surface tangent plane -> (u_flow, v_flow)
        flow3 = flow3 - ln * np.sum(flow3 * ln, axis=1, keepdims=True)
        flow3 /= np.maximum(np.linalg.norm(flow3, axis=1, keepdims=True), 1e-6)
        fu = np.sum(flow3 * ltan, axis=1)
        fv = -np.sum(flow3 * lbt, axis=1)  # flip V to match glTF top-down UV
        flen = np.maximum(np.hypot(fu, fv), 1e-6)
        fu = 0.5 + 0.48 * (fu / flen)
        fv = 0.5 + 0.48 * (fv / flen)

        is_fur = name not in ("Cornea.L", "Cornea.R", "Rhinarium", "Lip and oral cavity", "Canine 1.L", "Canine 1.R", "Canine 2.L", "Canine 2.R")
        cov = np.full(n_loops, 1.0 if is_fur else 0.0, "f4")
        # Soften coverage on paws/claws at the very bottom of feet & fingertips
        if name in ("Haunches and chest",):
            cov *= np.clip((lp[:, 2] - 0.015) / 0.04, 0.25, 1.0)

        # Ear SSS thinness (R), fur length (G), deterministic clump (B)
        thin = np.zeros(n_loops, "f4")
        if name.startswith("Pinna"):
            # Inner ear shell faces forward (-Y) and sits mid-to-upper pinna away from thick base
            sg = 1.0 if name.endswith(".L") else -1.0
            front_face = np.clip(-ln[:, 1] * 1.15 + 0.15, 0.0, 1.0)
            height_t = np.clip((lp[:, 2] - 0.79) / 0.14, 0.0, 1.0) * (1.0 - np.clip((lp[:, 2] - 0.94) / 0.06, 0.0, 1.0))
            lat_t = np.clip((sg * lp[:, 0] - 0.15) / 0.11, 0.0, 1.0) * (1.0 - np.clip((sg * lp[:, 0] - 0.27) / 0.06, 0.0, 1.0))
            thin = np.clip(front_face * height_t * lat_t * 1.35, 0.0, 0.95)

        if not is_fur:
            flen_mask = np.zeros(n_loops, "f4")
        elif name in ("Crown and lion ruff", "Brush tail"):
            flen_mask = np.full(n_loops, 0.90, "f4")
        elif name in ("Haunches and chest", "Relaxed forepaw", "Raised forepaw"):
            flen_mask = np.full(n_loops, 0.72, "f4")
        elif name.startswith("Pinna"):
            flen_mask = np.full(n_loops, 0.55, "f4")
        else:
            flen_mask = np.full(n_loops, 0.42, "f4")

        # Clump hash channel (distinct from G for shader & unit test contract)
        clump = (
            0.55
            + 0.35 * np.sin(lp[:, 0] * 115.0 + lp[:, 2] * 92.0) * np.cos(lp[:, 1] * 107.0 - lp[:, 2] * 73.0)
        ) * (1.0 if is_fur else 0.0)

        # Elder silvering mask: muzzle, brows, ruff tips, crown, ear tips
        elder = np.zeros(n_loops, "f4")
        if is_fur:
            if name in ("Whisker cushions", "Lower jaw"):
                elder = np.full(n_loops, 0.65, "f4")
            elif name == "Facial mask":
                # Brows & cheeks
                brow = np.exp(-(((np.abs(lp[:, 0]) - 0.085) / 0.06) ** 2 + ((lp[:, 2] - 0.80) / 0.05) ** 2))
                cheek = np.exp(-(((np.abs(lp[:, 0]) - 0.13) / 0.07) ** 2 + ((lp[:, 2] - 0.66) / 0.06) ** 2))
                elder = np.clip(0.22 + 0.55 * brow + 0.45 * cheek, 0.0, 0.85)
            elif name == "Crown and lion ruff":
                crown = np.clip((lp[:, 2] - 0.82) / 0.12, 0.0, 1.0)
                ruff = np.clip((np.abs(lp[:, 0]) - 0.13) / 0.12, 0.0, 1.0) * np.clip((0.72 - lp[:, 2]) / 0.16, 0.0, 1.0)
                elder = np.clip(0.18 + 0.48 * crown + 0.55 * ruff, 0.0, 0.82)
            elif name.startswith("Pinna"):
                elder = np.clip((lp[:, 2] - 0.86) / 0.12, 0.12, 0.65)
            elif name == "Brush tail":
                elder = np.clip((lp[:, 2] - 0.38) / 0.22, 0.10, 0.55)
            else:
                elder = np.full(n_loops, 0.16, "f4")

        # Per-part authored roughness
        if name.startswith("Cornea"):
            rough = 0.04
        elif name == "Rhinarium":
            rough = 0.24
        elif name.startswith(("Canine", "Lip and")):
            rough = 0.42
        else:
            rough = 0.82

        all_uvs.append(luvs)
        all_tris.append(ltris + loop_offset)
        all_flow.append(np.column_stack((fu, fv, cov)))
        all_sss.append(np.column_stack((thin, flen_mask, clump)))
        all_elder.append(elder[:, None])
        all_rough.append(np.full((n_loops, 1), rough, "f4"))
        loop_offset += n_loops

    uvs_cat = np.concatenate(all_uvs, axis=0)
    tris_cat = np.concatenate(all_tris, axis=0)
    flow_cat = np.concatenate(all_flow, axis=0)
    sss_cat = np.concatenate(all_sss, axis=0)
    elder_cat = np.concatenate(all_elder, axis=0)
    rough_cat = np.concatenate(all_rough, axis=0)

    # Rasterize flow, sss, elder, roughness at 1024 then upsample or direct 2048 (direct 1024->2048 takes 2s vs 8s)
    # Wait: 2048 rasterization with 16k small UV tris is super fast (~3 seconds in NumPy)! Let's do full 2048!
    flow_img, _ = rasterize_triangles_uv(size, uvs_cat, tris_cat, flow_cat, bg=[0.5, 0.5, 1.0])
    sss_img, _ = rasterize_triangles_uv(size, uvs_cat, tris_cat, sss_cat, bg=[0.0, 0.5, 0.5])
    elder_mask, _ = rasterize_triangles_uv(size, uvs_cat, tris_cat, elder_cat, bg=[0.0])
    rough_img, _ = rasterize_triangles_uv(size, uvs_cat, tris_cat, rough_cat, bg=[0.82])

    # Build Elder silvered albedo: blend softly toward warm frosted silver-cream while preserving shading contrast
    luma = (0.299 * albedo[:, :, 0] + 0.587 * albedo[:, :, 1] + 0.114 * albedo[:, :, 2])[:, :, None]
    silver_tone = np.clip(luma * 0.82 + 0.26, 0.0, 0.94) * np.array([0.97, 0.95, 0.92], "f4")[None, None, :]
    w_elder = elder_mask[:, :, 0:1] * 0.72
    elder_albedo = np.clip(albedo * (1.0 - w_elder) + silver_tone * w_elder, 0.0, 1.0)

    # Build packed roughness-ao.png (R=AO, G=Roughness, B=0 Metallic)
    rough_ao = np.zeros((size, size, 3), "f4")
    rough_ao[:, :, 0] = ao_map
    rough_ao[:, :, 1] = rough_img[:, :, 0]
    rough_ao[:, :, 2] = 0.0

    # Save all 8 external groom textures
    save_image_rgba(GROOM_DIR / "albedo.png", albedo, is_srgb=True)
    save_image_rgba(GROOM_DIR / "elder-albedo.png", elder_albedo, is_srgb=True)
    save_image_rgba(GROOM_DIR / "fur-normal.png", normal_map, is_srgb=False)
    save_image_rgba(GROOM_DIR / "roughness-ao.png", rough_ao, is_srgb=False)
    save_image_rgba(GROOM_DIR / "fur-flow.png", flow_img, is_srgb=False)
    save_image_rgba(GROOM_DIR / "ear-sss.png", sss_img, is_srgb=False)

    # Copy 1024^2 fur card maps cleanly
    (GROOM_DIR / "guard-hairs.png").write_bytes((STUDIO_TEX / "Fur color and coverage.png").read_bytes())
    (GROOM_DIR / "guard-hairs-normal.png").write_bytes((STUDIO_TEX / "Fur normal.png").read_bytes())

    # Update Blender materials so Blender proofs render our exact new clean textures!
    albedo_im = bpy.data.images.load(str(GROOM_DIR / "albedo.png"), check_existing=False)
    albedo_im.colorspace_settings.name = "sRGB"
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image and node.image.name.startswith("Coat color"):
                node.image = albedo_im
        if mat.name == "Norn Panda | Iris and sclera":
            bs = mat.node_tree.nodes.get("Principled BSDF")
            if bs:
                bs.inputs["Emission Strength"].default_value = 0.0
                bs.inputs["Roughness"].default_value = 0.04
                bs.inputs["Specular IOR Level"].default_value = 0.5
                if "Coat Weight" in bs.inputs:
                    bs.inputs["Coat Weight"].default_value = 1.0
                    bs.inputs["Coat Roughness"].default_value = 0.035

    print("BAKED 8 external groom textures into", GROOM_DIR, flush=True)


def solve_symmetric_performances(rig, B, body_names, chains):
    """Re-solve the 24 curated gameplay clips against the symmetric arm skeleton + expressive negative mouths."""
    arm = rig.data
    rest = {n: arm.bones[n].matrix_local.copy() for n in body_names}
    rel = {n: rest[B[n][0]].inverted() @ rest[n] if B[n][0] else rest[n].copy() for n in body_names}
    I = Quaternion((1, 0, 0, 0))

    def rot(v):
        return Euler(tuple(math.radians(float(k)) for k in v), "XYZ").to_quaternion()

    def qframe(v, normal):
        y = Vector(v).normalized()
        z = Vector(normal) - y * y.dot(Vector(normal))
        if z.length < 1e-5:
            z = Vector((1, 0, 0)) - y * y.x
        z.normalize()
        x = y.cross(z).normalized()
        return Matrix((x, y, z)).transposed().to_quaternion()

    class SymSkeleton:
        def __init__(self):
            self.q = {n: I.copy() for n in body_names}
            self.l = {n: Vector((0, 0, 0)) for n in body_names}
            self.world = {}

        def reset(self):
            self.world.clear()

        def fk(self, n):
            if n not in self.world:
                p = B[n][0]
                local = rel[n] @ Matrix.LocRotScale(self.l[n], self.q[n], None)
                self.world[n] = self.fk(p) @ local if p else local
            return self.world[n]

        def delta(self, n, e=(0, 0, 0), t=(0, 0, 0)):
            r = rest[n].to_quaternion()
            self.q[n] = r.inverted() @ rot(e) @ r
            self.l[n] = r.inverted() @ Vector(t)
            self.reset()

        def orient(self, n, q):
            p = B[n][0]
            r = (self.fk(p).to_quaternion() @ rel[n].to_quaternion()) if p else rel[n].to_quaternion()
            self.q[n] = r.inverted() @ q
            self.reset()

        def aim(self, n, v):
            current = self.fk(n).to_quaternion()
            ori = current @ Vector((0, 1, 0))
            self.orient(n, ori.rotation_difference(Vector(v).normalized()) @ current)

        def ik(self, n1, n2, target, pole):
            a = self.fk(n1).translation
            vec = target - a
            axis = vec.normalized()
            l1 = arm.bones[n1].length
            l2 = arm.bones[n2].length
            d = min(l1 + l2 - 0.00015, max(abs(l1 - l2) + 0.00015, vec.length))
            bend = pole - axis * axis.dot(pole)
            if bend.length < 0.001:
                bend = Vector((1, 0, 0)) - axis * axis.x
            bend.normalize()
            along = (d * d + l1 * l1 - l2 * l2) / (2 * d)
            elbow = a + axis * along + bend * math.sqrt(max(0.0, l1 * l1 - along * along))
            self.aim(n1, elbow - a)
            self.aim(n2, a + axis * d - elbow)

    # Patch pl.defaults() temporarily so resting wrists are naturally symmetric
    orig_defaults = pl.defaults

    def sym_defaults():
        st = orig_defaults()
        st["wrist"] = [pl.V(0.184, -0.095, 0.348), pl.V(-0.184, -0.095, 0.348)]
        st["hand"] = [pl.V(-0.18, -0.32, -0.93), pl.V(0.18, -0.32, -0.93)]
        st["normal"] = [pl.V(-0.72, 0.68, 0.0), pl.V(0.72, 0.68, 0.0)]
        st["lip_rot"] = [pl.V(0, 0, 0), pl.V(0, 0, 0)]
        st["lip_y"] = [0.0, 0.0]
        return st

    pl.defaults = sym_defaults

    # Build ground points from current symmetric meshes for Sleep curled grounding
    ground_p, ground_i, ground_w = [], [], []
    bidx = {n: i for i, n in enumerate(body_names)}
    for meshname in ("Haunches and chest", "Crown and lion ruff", "Raised forepaw", "Relaxed forepaw", "Pinna.R", "Pinna.L", "Brush tail", "Whisker cushions"):
        o = bpy.data.objects[meshname]
        m = o.data
        p = np.empty((len(m.vertices), 3), "f4")
        m.vertices.foreach_get("co", p.ravel())
        sel = np.arange(0, len(p), max(1, len(p) // 1600))
        vg = {g.index: bidx[g.name] for g in o.vertex_groups if g.name in bidx}
        ids = np.zeros((len(sel), 4), "i4")
        ws = np.zeros((len(sel), 4), "f4")
        for k, vi in enumerate(sel):
            gs = sorted([(vg[q.group], q.weight) for q in m.vertices[int(vi)].groups if q.group in vg and q.weight > 1e-6], key=lambda a: -a[1])[:4]
            if not gs:
                gs = [(0, 1.0)]
            for j, (jj, w) in enumerate(gs):
                ids[k, j] = jj
                ws[k, j] = w
            ws[k] /= max(ws[k].sum(), 1e-6)
        ground_p.append(np.column_stack((p[sel], np.ones(len(sel), "f4"))))
        ground_i.append(ids)
        ground_w.append(ws)
    ground_points = np.concatenate(ground_p)
    ground_ids = np.concatenate(ground_i)
    ground_weights = np.concatenate(ground_w)

    def perform(n, t):
        sk = SymSkeleton()
        saved_defaults = pl.defaults
        pl.defaults = sym_defaults
        try:
            v = pl.state(n, t)
        finally:
            pl.defaults = saved_defaults

        # Fix #2: Genuine frown / grimace / scowl on negative emotions (closed/tense jaw, no grin!)
        if n == "Anger":
            v["jaw"] = -13.0
            for i, sg in enumerate((1, -1)):
                v["brow"][i] = -0.024
                v["browtilt"][i] = sg * -34.0
                v["lip"][i] = -0.018
                v["lip_y"][i] = 0.008
                v["lip_rot"][i] = pl.V(-12.0, sg * -20.0, sg * 14.0)
                v["blink"][i] = max(v["blink"][i], 0.40)
        elif n == "Fear":
            v["jaw"] = -5.5
            for i, sg in enumerate((1, -1)):
                v["brow"][i] = 0.018
                v["browtilt"][i] = sg * 24.0
                v["lip"][i] = -0.017
                v["lip_y"][i] = 0.007
                v["lip_rot"][i] = pl.V(8.0, sg * -16.0, sg * 10.0)
        elif n == "Sadness":
            v["jaw"] = -11.5
            v["head"][0] = min(v["head"][0], 10.5)
            for i, sg in enumerate((1, -1)):
                v["brow"][i] = 0.012
                v["browtilt"][i] = sg * 22.0
                v["lip"][i] = -0.016
                v["lip_y"][i] = 0.006
                v["lip_rot"][i] = pl.V(6.0, sg * -18.0, sg * 8.0)
                v["blink"][i] = max(v["blink"][i], 0.34)
        elif n == "Disgust":
            v["jaw"] = -12.0
            v["muzzle"] = 0.009
            v["lip"][0] = 0.014
            v["lip"][1] = -0.014
            v["lip_y"] = [0.004, 0.006]
            v["lip_rot"] = [pl.V(-10.0, 12.0, -8.0), pl.V(6.0, 16.0, -10.0)]

        qbody = rot((v["whole"], v["roll"], v["yaw"]))
        hip = Vector((0, 0, 0.245))
        rootTrans = Vector(v["root"]) + hip - qbody @ hip
        sk.delta("Root", (v["whole"], v["roll"], v["yaw"]), rootTrans)
        sk.delta("Pelvis", t=v["pel"])
        sk.delta("Spine", v["back"])
        sk.delta("Chest", v["chest"])
        sk.delta("Neck", v["neck"])
        sk.delta("Head", v["head"])
        sk.delta("Jaw", (v["jaw"], 0, 0))
        sk.delta("Muzzle", t=(0, -v["muzzle"], v["muzzle"] * 0.3))

        for i, sd in enumerate(("L", "R")):
            sg = 1 if i == 0 else -1
            sk.delta("Ear." + sd, v["ear"][i])
            sk.delta("EarTip." + sd, (0, sg * v["earTip"][i], 0))
            sk.delta("Eye." + sd, (v["gaze"][0], 0, v["gaze"][1]))
            sk.delta("Brow." + sd, (0, v["browtilt"][i], 0), (0, -abs(v["brow"][i]) * 0.15, v["brow"][i]))
            sk.delta("Cheek." + sd, t=(sg * v["cheek"][i] * 0.16, -abs(v["cheek"][i]) * 0.16, v["cheek"][i]))
            sk.delta("Lip." + sd, tuple(v["lip_rot"][i]), (sg * v["lip"][i] * 0.50, v["lip_y"][i], v["lip"][i]))

            wrist = Vector(v["wrist"][i])
            wrist.z += max(0.0, v["pel"][2]) * 0.95
            raise_amt = max(0.0, (wrist.z - 0.505) / 0.15)
            sk.delta("Clavicle." + sd, (0, -sg * 13 * raise_amt, 0), t=(0, -0.008 * raise_amt, 0.015 * raise_amt))
            goal = qbody @ wrist + rootTrans
            if v["eat"] and (i == 1 or n == "Drink"):
                touch = sk.fk("Mouth socket").translation
                toward = Vector(v["hand"][i]).normalized()
                reach = touch - toward * 0.072 + Vector((sg * (0.013 if n == "Drink" else 0.006), -0.009, 0))
                goal = goal.lerp(reach, v["eat"])
                sk.delta("Clavicle." + sd, (0, -sg * 5 * v["eat"], sg * 5 * v["eat"]), t=(-sg * 0.009 * v["eat"], -0.039 * v["eat"], 0.010 * v["eat"]))
            sk.ik("UpperArm." + sd, "Forearm." + sd, goal, qbody @ Vector(v["armPole"][i]))

            base = Vector(B["Palm." + sd][2]) - Vector(B["Palm." + sd][1])
            # Both palms now share symmetric downward-relaxed rest orientation!
            normal = (0.0, 0.97, -0.24)
            qrest = qframe(base, normal)
            qgoal = qframe(v["hand"][i], v["normal"][i])
            handWorld = qbody @ qgoal @ qrest.inverted() @ rest["Palm." + sd].to_quaternion()
            sk.orient("Palm." + sd, handWorld)

            for digit in ("Thumb", "Index", "Middle", "Outer"):
                c = v["curl"][i] * (0.14 if digit == "Index" and v["point"][i] else 1.0)
                for j, angle in [("01", 51), ("02", 61)]:
                    bn = digit + "." + j + "." + sd
                    bv = (Vector(B[bn][2]) - Vector(B[bn][1])).normalized()
                    palmar = Vector(normal)
                    if digit == "Thumb":
                        palmar = (palmar * 0.50 + Vector((sg * 0.80, 0.0, 0.0))).normalized()
                    axis = bv.cross(palmar).normalized()
                    r = rest[bn].to_quaternion()
                    sk.q[bn] = r.inverted() @ Quaternion(axis, math.radians(angle * c)) @ r
                    sk.reset()

            ft = Vector(v["foot"][i])
            pitch = v["footpitch"][i]
            ft.z += max(0.0, -math.sin(math.radians(pitch)) * 0.10, math.sin(math.radians(pitch)) * 0.033)
            sk.ik("Thigh." + sd, "Shin." + sd, qbody @ ft + rootTrans, qbody @ Vector(v["legPole"][i]))
            bn = "Foot." + sd
            sk.orient(bn, qbody @ rot((-pitch, 0, 0)) @ rest[bn].to_quaternion())
            sk.delta("Toe." + sd, (-v["toes"][i], 0, 0))

        for i in range(6):
            a, b, c = v["tail"]
            sk.delta("Tail.%02d" % (i + 1), (a * (0.15 + 0.025 * i), c * 0.19, b * (0.19 + 0.02 * i)))

        if v["sleep"] > 0:
            matrices = np.asarray([np.array(sk.fk(bn) @ rest[bn].inverted()) for bn in body_names])
            M = matrices[ground_ids]
            pz = np.sum(M[:, :, 2, :] * ground_points[:, None, :], axis=-1)
            lowest = float(np.min(np.sum(pz * ground_weights, axis=-1)))
            sk.l["Root"] += rest["Root"].to_quaternion().inverted() @ Vector((0, 0, -lowest * v["sleep"]))
            sk.reset()

        return sk, np.clip(v["blink"], 0.0, 1.0).tolist()

    def chain_angles(group, name, phase, ci, ji):
        speed = {"Travel": 1.85, "Emotion": 1.15, "Movement": 1.30, "Gesture": 1.2}.get(group, 0.78)
        if "Run" in name or "Jump" in name:
            speed = 2.25
        if name in ("Sleep curled", "Sadness", "Fatigue"):
            speed = 0.50
        motion = 2 if any(k in name for k in ("Run", "Walk", "Swim", "Carry walk")) else 1
        k = math.tau * motion * phase
        a = (1.8 + 0.65 * ji) * speed
        off = 0.52 * ci - 0.40 * ji
        return (math.sin(k + off) * a, math.sin(k + off + 1.4) * a * 0.24, math.sin(k + off - 0.7) * a * 0.61)

    solved = []
    for group, name, duration, loop in CURATED_CLIPS:
        step = 2 if duration <= 60 else 3
        frames = np.unique(np.r_[np.arange(1, duration + 2, step), duration + 1]).astype("f4")
        samples = [perform(name, float((f - 1) / duration)) for f in frames]
        Q = np.array([[[*sk.q[bn]] for bn in body_names] for sk, _ in samples], dtype="f4")
        T = np.array([[[*sk.l[bn]] for bn in body_names] for sk, _ in samples], dtype="f4")
        BL = np.array([bl for _, bl in samples], dtype="f4")
        for j in range(1, len(Q)):
            flip = (Q[j] * Q[j - 1]).sum(1) < 0
            Q[j, flip] *= -1.0

        hframes = np.unique(np.r_[np.arange(1, duration + 2, 3), duration + 1]).astype("f4")
        hfrac = (hframes - 1.0) / duration
        HQ = np.empty((len(hframes), len(chains) * 4, 4), dtype="f4")
        for ci, _ in enumerate(chains):
            for ji in range(4):
                HQ[:, ci * 4 + ji] = np.array(
                    [tuple(Euler(tuple(math.radians(a) for a in chain_angles(group, name, float(t), ci, ji)), "XYZ").to_quaternion()) for t in hfrac],
                    dtype="f4",
                )
        solved.append(dict(group=group, name=name, duration=duration, loop=loop, frames=frames, q=Q, t=T, blink=BL, hframes=hframes, hq=HQ))

    pl.defaults = orig_defaults
    print(f"SOLVED {len(solved)} symmetric gameplay animations cleanly", flush=True)
    return solved, perform


def decimate_copy(obj, ratio: float):
    """Create a temporary decimated mesh copy preserving UVs and vertex groups."""
    me = obj.data.copy()
    tmp = bpy.data.objects.new(obj.name + "_lodtmp", me)
    bpy.context.collection.objects.link(tmp)
    for g in obj.vertex_groups:
        tmp.vertex_groups.new(name=g.name)
    for v in obj.data.vertices:
        for g in v.groups:
            if g.weight > 1e-6:
                tmp.vertex_groups[g.group].add([v.index], g.weight, "REPLACE")
    if ratio < 0.999:
        mod = tmp.modifiers.new("Decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        mod.delimit = {"UV"}
    deps = bpy.context.evaluated_depsgraph_get()
    ev = tmp.evaluated_get(deps)
    out_me = bpy.data.meshes.new_from_object(ev)
    out_vgs = {g.index: g.name for g in tmp.vertex_groups}
    bpy.data.objects.remove(tmp, do_unlink=True)
    bpy.data.meshes.remove(me)
    return out_me, out_vgs


def extract_object_arrays(mesh, vg_index_to_name, bone_remap, inds, custom_normals=False, want_vcol=False, blink_delta=None):
    """Extract glTF-space POSITION, NORMAL, TEXCOORD_0, TANGENT, JOINTS_0, WEIGHTS_0, indices."""
    mesh.calc_loop_triangles()
    n_verts = len(mesh.vertices)
    p = np.empty((n_verts, 3), "f4")
    mesh.vertices.foreach_get("co", p.ravel())
    norm = np.empty_like(p)
    mesh.vertices.foreach_get("normal", norm.ravel())
    lvid = np.empty(len(mesh.loops), "i4")
    mesh.loops.foreach_get("vertex_index", lvid)
    index = np.empty((len(mesh.loop_triangles), 3), "i4")
    mesh.loop_triangles.foreach_get("loops", index.ravel())
    if mesh.uv_layers:
        uv = np.empty((len(mesh.loops), 2), "f4")
        mesh.uv_layers.active.uv.foreach_get("vector", uv.ravel())
        uv[:, 1] = 1.0 - uv[:, 1]
    else:
        uv = np.zeros((len(mesh.loops), 2), "f4")

    # Split vertices only at real UV seams
    pack = np.empty(len(mesh.loops), dtype=[("v", "i4"), ("u", "i4"), ("w", "i4")])
    pack["v"] = lvid
    pack["u"] = np.rint(uv[:, 0] * 1e6).astype("i4")
    pack["w"] = np.rint(uv[:, 1] * 1e6).astype("i4")
    _, rep, remap = np.unique(pack, return_index=True, return_inverse=True)
    v = lvid[rep]
    idxbuf = remap[index].astype("u4").ravel()

    js = np.zeros((n_verts, 4), np.uint8)
    ws = np.zeros((n_verts, 4), "f4")
    for i, vert in enumerate(mesh.vertices):
        acc_w = {}
        for q in vert.groups:
            if q.weight <= 1e-6 or q.group not in vg_index_to_name:
                continue
            bn = bone_remap(vg_index_to_name[q.group])
            ji = inds[bn]
            acc_w[ji] = acc_w.get(ji, 0.0) + q.weight
        gs = sorted(acc_w.items(), key=lambda a: -a[1])[:4]
        if not gs:
            gs = [(0, 1.0)]
        for k, (jj, w) in enumerate(gs):
            js[i, k] = jj
            ws[i, k] = w
    ws /= np.maximum(ws.sum(1, keepdims=True), 1e-8)

    out = dict(
        pos=p[v] @ C.T,
        norm=(norm[v] @ C.T),
        uv=uv[rep],
        joints=js[v],
        weights=ws[v],
        indices=idxbuf,
    )
    if custom_normals:
        cn = np.empty((len(mesh.corner_normals), 3), "f4")
        mesh.corner_normals.foreach_get("vector", cn.ravel())
        out["norm"] = cn[rep] @ C.T
    if mesh.uv_layers:
        mesh.calc_tangents(uvmap=mesh.uv_layers.active.name)
        tan = np.empty((len(mesh.loops), 3), "f4")
        sign = np.empty(len(mesh.loops), "f4")
        mesh.loops.foreach_get("tangent", tan.ravel())
        mesh.loops.foreach_get("bitangent_sign", sign)
        out["tangent"] = np.ascontiguousarray(np.column_stack((tan[rep] @ C.T, -sign[rep])), "f4")
    if want_vcol and "Fiber pigment" in mesh.color_attributes:
        col = np.empty((n_verts, 4), "f4")
        mesh.color_attributes["Fiber pigment"].data.foreach_get("color", col.ravel())
        out["color"] = col[v]
    if blink_delta is not None:
        out["blink_delta"] = blink_delta[v] @ C.T
    return out


def merge_chunks(chunks):
    """Concatenate multiple extracted mesh chunks into a single glTF primitive."""
    pos = np.concatenate([c["pos"] for c in chunks], axis=0)
    norm = np.concatenate([c["norm"] for c in chunks], axis=0)
    uv = np.concatenate([c["uv"] for c in chunks], axis=0)
    joints = np.concatenate([c["joints"] for c in chunks], axis=0)
    weights = np.concatenate([c["weights"] for c in chunks], axis=0)
    indices = []
    offset = 0
    for c in chunks:
        indices.append(c["indices"] + offset)
        offset += len(c["pos"])
    idx = np.concatenate(indices, axis=0)
    out = dict(
        pos=pos,
        norm=norm,
        uv=uv,
        joints=joints,
        weights=weights,
        indices=idx.astype("u2" if offset < 65536 else "u4"),
    )
    if all("tangent" in c for c in chunks):
        out["tangent"] = np.concatenate([c["tangent"] for c in chunks], axis=0)
    if all("color" in c for c in chunks):
        out["color"] = np.concatenate([c["color"] for c in chunks], axis=0)
    return out


def export_glb(
    out_path: Path,
    rig,
    B,
    body_names,
    chains,
    solved_clips,
    lod: int,
    elder: bool = False,
):
    """Write a compact external-texture GLB with merged primitives and LOD-appropriate bone count."""
    arm = rig.data
    fur_names = [f"Fur.{c['label']}.{i:02d}" for c in chains for i in range(1, 5)]
    fur_parent = {f"Fur.{c['label']}.{i:02d}": c["parent"] for c in chains for i in range(1, 5)}

    if lod == 0:
        joint_names = body_names + fur_names
        bone_remap = lambda bn: bn
    else:
        # LOD1 & LOD2: 23 core silhouette joints (strips 40 Fur.*, 16 digits, facial micro-bones, toes, outer tail)
        # while retaining Head, Ear.L/R, Spine, Tail.01, Palm.L/R for full gaze/stage/proportion parity!
        keep_lod_bones = {
            "Root", "Pelvis", "Spine", "Chest", "Neck", "Head",
            "Ear.L", "Ear.R",
            "Thigh.L", "Shin.L", "Foot.L", "Thigh.R", "Shin.R", "Foot.R",
            "UpperArm.L", "Forearm.L", "Palm.L", "UpperArm.R", "Forearm.R", "Palm.R",
            "Tail.01", "Tail.02", "Tail.03",
        }
        joint_names = [n for n in body_names if n in keep_lod_bones]

        def bone_remap(bn):
            if bn in keep_lod_bones:
                return bn
            if bn in fur_parent:
                return bone_remap(fur_parent[bn])
            if bn.startswith(("Thumb.", "Index.", "Middle.", "Outer.", "Grip.")):
                return "Palm." + bn[-1]
            if bn.startswith("Clavicle."):
                return "Chest"
            if bn.startswith("EarTip."):
                return "Ear." + bn[-1]
            if bn.startswith("Toe."):
                return "Foot." + bn[-1]
            if bn in ("Tail.04", "Tail.05", "Tail.06"):
                return "Tail.03"
            if bn in ("Jaw", "Muzzle", "Mouth socket") or bn.startswith(("Eye.", "Brow.", "Cheek.", "Lip.", "Blink.")):
                return "Head"
            return "Root"

    inds = {n: i for i, n in enumerate(joint_names)}
    body_inds = {n: i for i, n in enumerate(body_names)}
    buf = bytearray()

    doc = {
        "asset": {"version": "2.0", "generator": "A-Life Norn Panda Runtime Exporter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [],
        "meshes": [],
        "skins": [],
        "animations": [],
        "materials": [],
        "textures": [],
        "images": [],
        "accessors": [],
        "bufferViews": [],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
    }

    def view(bits: bytes, target=None):
        buf.extend(b"\0" * ((-len(buf)) % 4))
        off = len(buf)
        buf.extend(bits)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(bits)}
        if target:
            v["target"] = target
        doc["bufferViews"].append(v)
        return len(doc["bufferViews"]) - 1

    def acc(arr, typ="VEC3", target=None, limit=False):
        a = np.ascontiguousarray(arr)
        comp = {"f": 5126, "H": 5123, "B": 5121, "I": 5125}[a.dtype.char]
        count = len(a)
        v = {"bufferView": view(a.tobytes(), target), "componentType": comp, "count": count, "type": typ}
        if limit:
            shaped = a.reshape(count, -1)
            v["min"] = shaped.min(0).tolist()
            v["max"] = shaped.max(0).tolist()
        doc["accessors"].append(v)
        return len(doc["accessors"]) - 1

    def ext_tex(uri: str, name: str):
        j = len(doc["images"])
        doc["images"].append({"uri": uri, "name": name})
        doc["textures"].append({"sampler": 0, "source": j})
        return {"index": j}

    # External shared textures!
    albedo_uri = "groom/elder-albedo.png" if elder else "groom/albedo.png"
    t_albedo = ext_tex(albedo_uri, "elder-albedo" if elder else "albedo")
    t_normal = ext_tex("groom/fur-normal.png", "fur-normal")
    t_orm = ext_tex("groom/roughness-ao.png", "roughness-ao")
    if lod == 0:
        t_cards = ext_tex("groom/guard-hairs.png", "guard-hairs")
        t_cards_n = ext_tex("groom/guard-hairs-normal.png", "guard-hairs-normal")
        mat_specs = [
            ("Furred skin", 1.0, False),
            ("Iris and sclera", 0.04, False),
            ("Nasal leather", 0.24, False),
            ("Mouth and ivory", 0.42, False),
            ("Masked fur", 0.76, False),
            ("Whiskers", 0.52, False),
        ]
        for i, (label, rough, _) in enumerate(mat_specs):
            pbr = {"metallicFactor": 0.0, "roughnessFactor": rough}
            m = {"name": "Norn Panda | " + label, "pbrMetallicRoughness": pbr}
            if i < 4:
                pbr["baseColorTexture"] = t_albedo
                if i == 0:
                    pbr["metallicRoughnessTexture"] = t_orm
                m["normalTexture"] = t_normal
                m["occlusionTexture"] = {**t_orm, "strength": 0.45}
            elif i == 4:
                pbr["baseColorTexture"] = t_cards
                m.update(normalTexture=t_cards_n, alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)
            else:
                pbr["baseColorFactor"] = [0.64, 0.52, 0.44, 1.0]
            doc["materials"].append(m)
    else:
        # LOD1 & LOD2 carry 1 unified Furred skin material (shared atlas covers eyes & nose!) + 1 elder variant!
        t_elder = ext_tex("groom/elder-albedo.png", "elder-albedo")
        for tex_col, suffix in [(t_albedo, ""), (t_elder, " - elder")]:
            doc["materials"].append({
                "name": "Norn Panda | Furred skin" + suffix,
                "pbrMetallicRoughness": {"baseColorTexture": tex_col, "metallicFactor": 0.0, "roughnessFactor": 0.82},
            })

    # Skeleton nodes (in rest pose, matching inverse bind matrices cleanly)
    root = {"name": "Norn Panda", "children": [1]}
    doc["nodes"].append(root)
    inv = []
    baser = []
    baset = []
    for j, n in enumerate(joint_names):
        b = arm.bones[n]
        mat = b.matrix_local.copy()
        p = b.parent
        while p is not None and p.name not in inds:
            p = p.parent
        parent_name = p.name if p is not None else None
        local = arm.bones[parent_name].matrix_local.inverted() @ mat if parent_name else mat
        M = C4 @ np.array(local) @ C4.T
        q = Matrix(M.tolist()).to_quaternion()
        node = {
            "name": n,
            "translation": M[:3, 3].tolist(),
            "rotation": [q.x, q.y, q.z, q.w],
            "scale": [1.0, 1.0, 1.0],
        }
        baser.append([q.x, q.y, q.z, q.w])
        baset.append(M[:3, 3].copy())
        if parent_name:
            doc["nodes"][1 + inds[parent_name]].setdefault("children", []).append(1 + j)
        elif j > 0:
            root["children"].append(1 + j)
        inv.append((C4 @ np.array(mat.inverted()) @ C4.T).T.ravel())
        doc["nodes"].append(node)

    doc["skins"] = [{
        "name": "Norn performance skeleton",
        "joints": list(range(1, len(joint_names) + 1)),
        "inverseBindMatrices": acc(np.float32(inv), "MAT4"),
        "skeleton": 1,
    }]

    def add_prim(merged, mat_idx, targets=None):
        attrs = {
            "POSITION": acc(merged["pos"], "VEC3", 34962, limit=True),
            "NORMAL": acc(merged["norm"], "VEC3", 34962),
            "TEXCOORD_0": acc(merged["uv"], "VEC2", 34962),
            "JOINTS_0": acc(merged["joints"], "VEC4", 34962),
            "WEIGHTS_0": acc(merged["weights"], "VEC4", 34962),
        }
        if "tangent" in merged and lod == 0:
            attrs["TANGENT"] = acc(merged["tangent"], "VEC4", 34962)
        if "color" in merged:
            attrs["COLOR_0"] = acc(merged["color"], "VEC4", 34962)
        prim = {"attributes": attrs, "indices": acc(merged["indices"], "SCALAR", 34963), "material": mat_idx}
        if targets is not None:
            prim["targets"] = targets
        return prim

    col = bpy.data.collections["Game • retopology"]
    total_tris = 0
    eyelids_node_id = None

    if lod == 0:
        # Group all non-eyelid meshes into 6 primitives on ONE body mesh node!
        buckets = {0: [], 1: [], 2: [], 3: [], 4: [], 5: []}
        lid_chunks = {}
        for o in sorted(col.objects, key=lambda x: x.name):
            n = o.name
            vgs = {g.index: g.name for g in o.vertex_groups}
            if n.startswith("Upper and lower"):
                sd = n[-1]
                delta = np.load(STUDIO_RIG / f"game_blink_{sd}.npy")
                lid_chunks[sd] = extract_object_arrays(o.data, vgs, bone_remap, inds, blink_delta=delta)
                continue
            mat_idx = (
                4 if n == "Fur cards"
                else 5 if n == "Mystacial whiskers"
                else 1 if n.startswith("Cornea")
                else 2 if n == "Rhinarium"
                else 3 if n.startswith(("Canine", "Lip and"))
                else 0
            )
            buckets[mat_idx].append(
                extract_object_arrays(
                    o.data,
                    vgs,
                    bone_remap,
                    inds,
                    custom_normals=(n == "Fur cards"),
                    want_vcol=(n == "Fur cards"),
                )
            )

        body_prims = []
        for mat_idx in range(6):
            merged = merge_chunks(buckets[mat_idx])
            body_prims.append(add_prim(merged, mat_idx))
            total_tris += len(merged["indices"]) // 3
        body_mesh_id = len(doc["meshes"])
        doc["meshes"].append({"name": "Norn Panda | Body", "primitives": body_prims})
        body_node_id = len(doc["nodes"])
        doc["nodes"].append({"name": "Norn Panda | Body", "mesh": body_mesh_id, "skin": 0})
        root["children"].append(body_node_id)

        # Single merged Eyelids node with independent Blink.L and Blink.R morph targets (1 draw call!)
        cL, cR = lid_chunks["L"], lid_chunks["R"]
        nL, nR = len(cL["pos"]), len(cR["pos"])
        merged_lids = merge_chunks([cL, cR])
        dL = np.vstack((cL["blink_delta"], np.zeros((nR, 3), "f4")))
        dR = np.vstack((np.zeros((nL, 3), "f4"), cR["blink_delta"]))
        lid_targets = [
            {"POSITION": acc(dL, "VEC3", 34962, limit=True)},
            {"POSITION": acc(dR, "VEC3", 34962, limit=True)},
        ]
        lid_prim = add_prim(merged_lids, 0, targets=lid_targets)
        total_tris += len(merged_lids["indices"]) // 3
        lid_mesh_id = len(doc["meshes"])
        doc["meshes"].append({
            "name": "Norn Panda | Eyelids",
            "primitives": [lid_prim],
            "weights": [0.0, 0.0],
            "extras": {"targetNames": ["Blink.L", "Blink.R"]},
        })
        eyelids_node_id = len(doc["nodes"])
        doc["nodes"].append({"name": "Norn Panda | Eyelids", "mesh": lid_mesh_id, "skin": 0})
        root["children"].append(eyelids_node_id)
    else:
        # LOD1 (~2800 tris) & LOD2 (~950 tris): 1 mesh node, 1 SINGLE primitive (6x fewer draw calls!)
        ratio_fur = 0.095 if lod == 1 else 0.030
        ratio_eye = 0.10 if lod == 1 else 0.035
        ratio_nose = 0.10 if lod == 1 else 0.040
        chunks = []
        for o in sorted(col.objects, key=lambda x: x.name):
            n = o.name
            if n in ("Fur cards", "Mystacial whiskers") or n.startswith(("Canine", "Lip and")):
                continue
            ratio = ratio_eye if n.startswith("Cornea") else ratio_nose if n == "Rhinarium" else ratio_fur
            if lod == 2 and n in ("Pinna.L", "Pinna.R", "Brush tail", "Relaxed forepaw", "Raised forepaw"):
                ratio = max(ratio, 0.042)
            dec_me, dec_vgs = decimate_copy(o, ratio)
            if len(dec_me.polygons) > 0:
                chunks.append(extract_object_arrays(dec_me, dec_vgs, bone_remap, inds))
            bpy.data.meshes.remove(dec_me)

        merged = merge_chunks(chunks)
        prim = add_prim(merged, 0)
        total_tris += len(merged["indices"]) // 3
        mid = len(doc["meshes"])
        doc["meshes"].append({"name": f"Norn Panda | LOD{lod}", "primitives": [prim]})
        nid = len(doc["nodes"])
        doc["nodes"].append({"name": f"Norn Panda | LOD{lod}", "mesh": mid, "skin": 0})
        root["children"].append(nid)

    # Animations
    def mult(a, b):
        av, bv = a[..., :3], b[..., :3]
        return np.concatenate((a[..., 3:] * bv + b[..., 3:] * av + np.cross(av, bv), a[..., 3:] * b[..., 3:] - np.sum(av * bv, axis=-1, keepdims=True)), axis=-1)

    def glm(q):
        q = q[..., [1, 2, 3, 0]].copy()
        q[..., :3] = q[..., :3] @ C.T
        return q

    br = np.float32(baser)
    bt = np.float32(baset)
    one_t_acc = acc(np.array([0.0], "f4"), "SCALAR", limit=True)
    one_scale_acc = acc(np.array([[1.0, 1.0, 1.0]], "f4"), "VEC3")

    for clip in solved_clips:
        anim = {
            "name": clip["name"],
            "samplers": [],
            "channels": [],
            "extras": {"loop": clip["loop"], "category": clip["group"], "fps": 24},
        }
        times = {}

        def channel(node_id, path, fr, val, typ):
            ft = np.asarray(fr, dtype="f4")
            vv = np.ascontiguousarray(val, "f4")
            # Reduce whole keyframes. A single held blink still needs one
            # weight per lid, including when both lids have equal values.
            if len(ft) > 1 and np.max(np.abs(vv - vv[0])) < 1e-6:
                ft = ft[:1]
                vv = vv[:1]
            if path == "weights":
                vv = vv.ravel()
            key = ft.tobytes()
            if key not in times:
                times[key] = acc(np.float32((ft - 1.0) / 24.0), "SCALAR", limit=True)
            smp = len(anim["samplers"])
            anim["samplers"].append({"input": times[key], "output": acc(vv, typ), "interpolation": "LINEAR"})
            anim["channels"].append({"sampler": smp, "target": {"node": node_id, "path": path}})

        frames = clip["frames"]
        Q_body_all = glm(clip["q"])
        T_body_all = clip["t"]
        BL = clip["blink"]

        for j, bn in enumerate(joint_names):
            if bn.startswith("Fur.") or bn.startswith("Blink."):
                continue
            bi = body_inds[bn]
            q_loc = mult(br[j : j + 1], Q_body_all[:, bi])
            channel(j + 1, "rotation", frames, q_loc, "VEC4")
            if bn in TRANSLATED_BONES:
                baseQ = br[j]
                local_t = T_body_all[:, bi].copy()
                if bn.startswith("Eye."):
                    local_t[:, 1] -= 0.014 * BL[:, 0 if bn.endswith(".L") else 1] ** 3
                t_g = local_t @ C.T
                z = 2.0 * np.cross(baseQ[:3], t_g)
                tr = bt[j] + t_g + baseQ[3] * z + np.cross(baseQ[:3], z)
                channel(j + 1, "translation", frames, tr, "VEC3")
            if bn in SCALED_INHERITED_BONES:
                # Guarantee scale reset every frame so inherited proportions & life-stage scales never accumulate!
                smp = len(anim["samplers"])
                anim["samplers"].append({"input": one_t_acc, "output": one_scale_acc, "interpolation": "STEP"})
                anim["channels"].append({"sampler": smp, "target": {"node": j + 1, "path": "scale"}})

        if lod == 0:
            H = mult(br[None, len(body_names) :], glm(clip["hq"]))
            for j in range(H.shape[1]):
                channel(len(body_names) + 1 + j, "rotation", clip["hframes"], H[:, j], "VEC4")
            # Merged Eyelids node with 2 morph weights [Blink.L, Blink.R]
            channel(eyelids_node_id, "weights", frames, BL, "SCALAR")

        doc["animations"].append(anim)

    doc["scenes"][0]["extras"] = {
        "forward": "Blender -Y maps to glTF +Z",
        "lod": lod,
        "triangles": total_tris,
        "joints": len(joint_names),
        "springChains": chains if lod == 0 else [],
    }
    doc["buffers"] = [{"byteLength": len(buf)}]
    raw = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    raw += b" " * ((-len(raw)) % 4)
    buf.extend(b"\0" * ((-len(buf)) % 4))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(raw) + len(buf)))
        f.write(struct.pack("<I4s", len(raw), b"JSON"))
        f.write(raw)
        f.write(struct.pack("<I4s", len(buf), b"BIN\0"))
        f.write(buf)

    print(
        f"EXPORTED {out_path.name:22s}: {out_path.stat().st_size/1024:7.1f} KiB | "
        f"meshes={len(doc['meshes'])} prims={[len(m['primitives']) for m in doc['meshes']]} | "
        f"tris={total_tris:5d} | joints={len(joint_names):3d} | clips={len(doc['animations'])}",
        flush=True,
    )


def apply_pose_to_rig(rig, body_names, sk, bl):
    for n in body_names:
        pb = rig.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = sk.q[n]
        pb.location = sk.l[n]
    rig.pose.bones["Blink.L"]["Closure"] = float(bl[0])
    rig.pose.bones["Blink.R"]["Closure"] = float(bl[1])
    for sd, val in (("L", bl[0]), ("R", bl[1])):
        o = bpy.data.objects[f"Upper and lower lids.{sd}"]
        if o.data.shape_keys and "Blink" in o.data.shape_keys.key_blocks:
            o.data.shape_keys.key_blocks["Blink"].value = float(val)
    bpy.context.view_layer.update()


def render_proofs_and_cameo(rig, body_names, perform):
    """Render clean Blender studio verification proofs + 256x256 RGBA Kinship cameo."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Ensure clean studio camera + warm 3-point lighting
    cam_data = bpy.data.cameras.new("ProofCam")
    cam_data.lens = 55.0
    cam = bpy.data.objects.new("ProofCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def aim_cam(loc, target, lens=55.0):
        cam_data.lens = lens
        cam.location = Vector(loc)
        d = Vector(target) - cam.location
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

    def render_tile(path: Path, res_x: int, res_y: int, transparent: bool = False):
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.film_transparent = transparent
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)

    # 1. Kinship Cameo (256x256 RGBA transparent close portrait with full ears + ruff!)
    sk, bl = perform("Easy breathing", 0.20)
    apply_pose_to_rig(rig, body_names, sk, bl)
    aim_cam((0.14, -1.28, 0.77), (0.0, 0.0, 0.72), lens=54.0)
    CAMEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    render_tile(CAMEO_PATH, 256, 256, transparent=True)
    print("RENDERED Kinship cameo:", CAMEO_PATH, flush=True)

    # 2. Proof 01: Full-body symmetric shoulders across 4 poses (Easy breathing, Walk, Joy, Wave right)
    pose_tiles = []
    for tag, clip_name, phase in [
        ("stand", "Easy breathing", 0.20),
        ("walk", "Walk", 0.25),
        ("joy", "Joy", 0.25),
        ("wave", "Wave right", 0.50),
    ]:
        sk, bl = perform(clip_name, phase)
        apply_pose_to_rig(rig, body_names, sk, bl)
        aim_cam((0.18, -2.05, 0.58), (0.0, 0.0, 0.48), lens=50.0)
        p = PROOF_DIR / f"_tmp_{tag}.png"
        render_tile(p, 480, 560, transparent=False)
        pose_tiles.append(load_image_rgba(p))
        p.unlink(missing_ok=True)
    grid1 = np.concatenate(pose_tiles, axis=1)
    save_image_rgba(PROOF_DIR / "proof_01_shoulders_and_poses.png", grid1, is_srgb=True)

    # 3. Proof 02: Face close-ups for Joy, Anger, Fear, Sadness (verifying soulful eyes + negative mouths!)
    emo_tiles = []
    for tag, clip_name, phase in [
        ("joy", "Joy", 0.25),
        ("anger", "Anger", 0.25),
        ("fear", "Fear", 0.25),
        ("sadness", "Sadness", 0.25),
    ]:
        sk, bl = perform(clip_name, phase)
        apply_pose_to_rig(rig, body_names, sk, bl)
        aim_cam((0.08, -1.16, 0.72), (0.0, -0.04, 0.69), lens=60.0)
        p = PROOF_DIR / f"_tmp_emo_{tag}.png"
        render_tile(p, 480, 480, transparent=False)
        emo_tiles.append(load_image_rgba(p))
        p.unlink(missing_ok=True)
    top = np.concatenate(emo_tiles[:2], axis=1)
    bot = np.concatenate(emo_tiles[2:], axis=1)
    save_image_rgba(PROOF_DIR / "proof_02_emotions_face.png", np.concatenate([top, bot], axis=0), is_srgb=True)

    # 4. Proof 03: Elder coat preview (swap albedo -> elder-albedo in place, render side-by-side)
    sk, bl = perform("Easy breathing", 0.20)
    apply_pose_to_rig(rig, body_names, sk, bl)
    aim_cam((0.20, -1.95, 0.58), (0.0, 0.0, 0.48), lens=52.0)
    p_adult = PROOF_DIR / "_tmp_adult.png"
    render_tile(p_adult, 512, 600, transparent=False)
    adult_img = load_image_rgba(p_adult)
    p_adult.unlink(missing_ok=True)

    elder_im = bpy.data.images.load(str(GROOM_DIR / "elder-albedo.png"), check_existing=False)
    elder_im.colorspace_settings.name = "sRGB"
    for mat in bpy.data.materials:
        if mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image and node.image.name.startswith("albedo"):
                    node.image = elder_im
    p_elder = PROOF_DIR / "_tmp_elder.png"
    render_tile(p_elder, 512, 600, transparent=False)
    elder_img = load_image_rgba(p_elder)
    p_elder.unlink(missing_ok=True)
    save_image_rgba(PROOF_DIR / "proof_03_adult_vs_elder.png", np.concatenate([adult_img, elder_img], axis=1), is_srgb=True)
    print("RENDERED Blender visual proofs in", PROOF_DIR, flush=True)


def write_life_stages_json():
    data = {
        "adult_reference_height_m": 1.0,
        "source_rest_height_m": 1.0,
        "lod_switch_distance_m": [22, 52],
        "bone_scale_space": "rest-local XYZ, composed with animation",
        "ear_roll_space": "Blender bone-local Z, positive on Ear.L and negative on Ear.R",
        "stages": {
            "Baby": {
                "scale": 0.56,
                "head": [1.14, 1.11, 1.13],
                "ears": [1.08, 1.10, 1.08],
                "ear_roll_deg": 10,
                "verified_reference_height_m": 0.58,
                "spine": [1.08, 0.96, 1.06],
            },
            "Child": {
                "scale": 0.68,
                "head": [1.08, 1.06, 1.07],
                "ears": [1.05, 1.06, 1.05],
                "ear_roll_deg": 6,
                "verified_reference_height_m": 0.69,
                "spine": [1.04, 0.98, 1.04],
            },
            "Adolescent": {
                "scale": 0.86,
                "head": [0.99, 1.0, 0.99],
                "ears": [1.02, 1.02, 1.02],
                "ear_roll_deg": 2,
                "verified_reference_height_m": 0.87,
                "spine": [0.98, 1.03, 0.98],
            },
            "Adult": {
                "scale": 1.0,
                "head": [1.0, 1.0, 1.0],
                "ears": [1.0, 1.0, 1.0],
                "ear_roll_deg": 0,
                "verified_reference_height_m": 1.0,
            },
            "Elder": {
                "scale": 0.99,
                "head": [1.0, 1.0, 1.0],
                "ears": [1.0, 1.0, 1.0],
                "ear_roll_deg": 2,
                "near_model": "hearthling_elder.glb",
                "distance_material_variant": "Elder",
                "verified_reference_height_m": 0.99,
            },
        },
        "scale_basis": "Multiply the existing adult actor scale by stage.scale. The Norn Panda rest mesh is natively 1.0 m tall.",
    }
    (OUT_DIR / "life-stages.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("UPDATED", OUT_DIR / "life-stages.json", flush=True)


def main():
    proofs_only = "--proofs-only" in sys.argv
    glbs_only = "--glbs-only" in sys.argv
    rig = bpy.data.objects["Norn Panda • skeleton"]
    chains = json.loads((STUDIO_RIG / "chains.json").read_text(encoding="utf-8"))
    B, body_names = build_symmetric_bone_defs()

    mirror_right_arm_in_blender(rig, B)
    if proofs_only:
        albedo_im = bpy.data.images.load(str(GROOM_DIR / "albedo.png"), check_existing=False)
        albedo_im.colorspace_settings.name = "sRGB"
        for mat in bpy.data.materials:
            if not mat.use_nodes:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image and node.image.name.startswith("Coat color"):
                    node.image = albedo_im
            if mat.name == "Norn Panda | Iris and sclera":
                bs = mat.node_tree.nodes.get("Principled BSDF")
                if bs:
                    bs.inputs["Emission Strength"].default_value = 0.0
                    bs.inputs["Roughness"].default_value = 0.04
                    bs.inputs["Specular IOR Level"].default_value = 0.5
                    if "Coat Weight" in bs.inputs:
                        bs.inputs["Coat Weight"].default_value = 1.0
                        bs.inputs["Coat Roughness"].default_value = 0.035
        _, perform = solve_symmetric_performances(rig, B, body_names, chains)
    else:
        if not glbs_only:
            paint_clean_eyes_and_bake_maps()
        solved_clips, perform = solve_symmetric_performances(rig, B, body_names, chains)

        export_glb(OUT_DIR / "hearthling.glb", rig, B, body_names, chains, solved_clips, lod=0, elder=False)
        export_glb(OUT_DIR / "hearthling_elder.glb", rig, B, body_names, chains, solved_clips, lod=0, elder=True)
        export_glb(OUT_DIR / "hearthling_lod1.glb", rig, B, body_names, chains, solved_clips, lod=1, elder=False)
        export_glb(OUT_DIR / "hearthling_lod2.glb", rig, B, body_names, chains, solved_clips, lod=2, elder=False)
        write_life_stages_json()
    if not glbs_only:
        render_proofs_and_cameo(rig, body_names, perform)
    print("ALL NORN PANDA RUNTIME ASSETS READY", flush=True)


if __name__ == "__main__":
    main()

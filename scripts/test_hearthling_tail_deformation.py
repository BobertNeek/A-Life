"""Check the shipping tail's closed surface and skinned cap in Blender 5.2."""

from collections import Counter
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "crates/alife_game_app/assets/creatures/hearthling"


def verify(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(ASSETS / (name + ".glb")))
    rig = bpy.data.objects["Hearthling_Rig"]
    ob = bpy.data.objects["Hearthling_Runtime"]
    mesh = ob.data
    mesh.calc_loop_triangles()
    coat = next(
        i
        for i, mat in enumerate(mesh.materials)
        if mat.name == "Hearthling | vertex-colored coat"
    )
    tails = {g.index for g in ob.vertex_groups if g.name.startswith("tail.")}
    selected = {
        v.index
        for v in mesh.vertices
        if any(g.group in tails and g.weight > 0.05 for g in v.groups)
    }
    faces = [
        tuple(tri.vertices)
        for tri in mesh.loop_triangles
        if tri.material_index == coat and all(i in selected for i in tri.vertices)
    ]
    ids = np.unique(faces)
    xyz = np.array([tuple(mesh.vertices[int(i)].co) for i in ids])
    coords, welded = np.unique(xyz.round(5), axis=0, return_inverse=True)
    local_faces = np.searchsorted(ids, faces)
    triangles = welded[local_faces]
    edges = Counter(
        tuple(sorted((int(a), int(b))))
        for face in triangles
        for a, b in zip(face, np.roll(face, 1))
    )
    assert (
        set(edges.values()) == {2} and len(coords) - len(edges) + len(triangles) == 2
    ), (name, Counter(edges.values()))
    tip = np.argmax(coords[:, 2])
    cap = np.any(triangles == tip, axis=1)
    assert cap.sum() >= 6 and np.all(triangles[cap] >= 0)
    cap_faces = local_faces[cap].tolist()
    rest_faces = local_faces[~cap].tolist()
    cap_keys, rest_keys = [
        list(map(set, rows.tolist())) for rows in (triangles[cap], triangles[~cap])
    ]
    scene, graph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    flat = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    for track in rig.animation_data.nla_tracks:
        track.mute = True
    minimum_area = float("inf")
    for clip in ("Hearthling_CuriousIdle", "Hearthling_Walk", "Hearthling_Sleep"):
        rig.animation_data.action = next(
            a for a in bpy.data.actions if a.name.startswith(clip)
        )
        for inherited in (0.90, 1.0, 1.10):
            for sample in range(289):
                frame = 1 + sample / 4
                scene.frame_set(int(frame), subframe=frame % 1)
                rig.pose.bones["tail.00"].scale *= Vector((inherited,) * 3)
                bpy.context.view_layer.update()
                ob.evaluated_get(graph).data.vertices.foreach_get("co", flat)
                points = flat.reshape(-1, 3)[ids]
                mesh_points = points.tolist()
                tips = points[cap_faces]
                area = (
                    np.linalg.norm(
                        np.cross(tips[:, 1] - tips[:, 0], tips[:, 2] - tips[:, 0]),
                        axis=1,
                    )
                    * 0.5
                )
                minimum_area = min(minimum_area, area.min())
                end = BVHTree.FromPolygons(mesh_points, cap_faces, all_triangles=True)
                rest = BVHTree.FromPolygons(mesh_points, rest_faces, all_triangles=True)
                for a, b in end.overlap(rest):
                    assert cap_keys[a] & rest_keys[b], (
                        name,
                        clip,
                        inherited,
                        frame,
                        a,
                        b,
                    )
            print(name, clip, inherited, "289 poses passed", flush=True)
    assert minimum_area > 0
    print(
        "Closed tail",
        name,
        len(faces),
        "triangles; minimum posed cap area",
        minimum_area,
        flush=True,
    )


for model in ("hearthling_lod2", "hearthling_lod1", "hearthling"):
    verify(model)

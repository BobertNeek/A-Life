"""Import the shipping GLB, check grounding, and render state/face previews."""
import bpy
import os
import sys
import numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('HEARTHLING_REVIEW_OUT', ROOT / 'target/artifacts/graphics'))
OUT.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'crates/alife_game_app/assets/creatures/hearthling/hearthling.blend'))
# Retain the authoring studio, but validate the exported geometry and animation.
for ob in list(bpy.context.scene.objects):
    if ob.name.startswith('Hearthling'):
        bpy.data.objects.remove(ob, do_unlink=True)
for action in list(bpy.data.actions):
    bpy.data.actions.remove(action)
bpy.ops.import_scene.gltf(filepath=str(ROOT / 'crates/alife_game_app/assets/creatures/hearthling/hearthling.glb'))
rig = bpy.data.objects['Hearthling_Rig']; scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
if os.environ.get('HEARTHLING_REVIEW_CPU') == '1':
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 2
scene.render.resolution_x = scene.render.resolution_y = 600
scene.render.resolution_percentage = 100
camera = scene.camera
camera.location = (3.2, -6.5, 2.5)
camera.rotation_euler = (Vector((0, 0, 1.18)) - camera.location).to_track_quat('-Z','Y').to_euler()
camera.data.ortho_scale = 3.15
for track in rig.animation_data.nla_tracks:
    track.mute = True

# Validate the paw profiles through every authored sample before rendering.
# Also sample the interpolated sleep pose at quarter-frame intervals; this is
# a discrete regression, not a guarantee of clearance at every instant.
# Contact must belong to feet (or the folded hindquarters in the existing sleep
# clip), never an enlarged hand/ear.
merged = bpy.data.objects['Hearthling_Runtime']
groups = {g.index: g.name for g in merged.vertex_groups}
indices = {name: [] for name in ['feet', 'hindquarters', 'hands', 'ears']}
for v in merged.data.vertices:
    names = {groups[g.group] for g in v.groups if g.weight > .25}
    for part, matches in [
        ('feet', any(n.startswith('foot.') for n in names)),
        ('hindquarters', 'pelvis' in names or
         any(n.startswith(('thigh.', 'shin.')) for n in names)),
        ('hands', any(n.startswith('hand.') for n in names)),
        ('ears', any(n.startswith('ear.') for n in names)),
    ]:
        if matches:
            indices[part].append(v.index)
assert all(indices.values()), 'Missing expected skin regions'

# Ground-height checks alone cannot detect a hand disappearing into a folded
# knee. Test the two separated skin regions, not adjacent wrist/forearm faces.
merged.data.calc_loop_triangles()
weights = [{groups[g.group]: g.weight for g in v.groups} for v in merged.data.vertices]
triangles = [tuple(t.vertices) for t in merged.data.loop_triangles
             if 'vertex-colored coat' in merged.data.materials[t.material_index].name]
sleep_surfaces = {}
for side in ['L', 'R']:
    hand_name = 'hand.' + side
    hand_faces = [t for t in triangles if any(weights[i].get(hand_name, 0) > .85 for i in t)]
    leg_faces = [t for t in triangles
                 if any(sum(weights[i].get(n + '.' + side, 0) for n in ['thigh', 'shin']) > .25
                        for i in t)
                 and all(weights[i].get(hand_name, 0) < .1 for i in t)]
    assert hand_faces and leg_faces, ('Missing sleep clearance regions', side)
    sleep_surfaces[side] = (hand_faces, leg_faces)

def surface_tree(points, faces):
    vertices = sorted({i for face in faces for i in face})
    remap = {i: j for j, i in enumerate(vertices)}
    return BVHTree.FromPolygons([points[i] for i in vertices],
                               [tuple(remap[i] for i in face) for face in faces],
                               all_triangles=True)

# A front/back ray grid covers the formerly visible tunnel in the shipping
# tail, in the neutral idle pose. This is a discrete aperture regression, not
# a continuous-time or inherited-appearance guarantee.
rig.animation_data.action = next(a for a in bpy.data.actions if a.name.startswith('Hearthling_CuriousIdle'))
scene.frame_set(1)
bpy.context.view_layer.update()
evaluated = merged.evaluated_get(bpy.context.evaluated_depsgraph_get())
points = [evaluated.matrix_world @ v.co for v in evaluated.data.vertices]
tail_faces = [t for t in triangles if any(
    any(name.startswith('tail.') and weight > .05 for name, weight in weights[i].items())
    for i in t)]
assert tail_faces, 'Missing tail surface'
tail_tree = surface_tree(points, tail_faces)
upper_tail = [points[i] for i, w in enumerate(weights) if w.get('tail.03', 0) > .85]
ray_center = sum(upper_tail, Vector((0,0,0))) / len(upper_tail)
for side in (-1, 1):
    for x_offset in range(-5, 6):
        for z_offset in range(-5, 6):
            origin = Vector((ray_center.x + x_offset * .002, side * 10,
                             ray_center.z + z_offset * .002))
            location, _, _, _ = tail_tree.ray_cast(origin, Vector((0, -side, 0)), 20)
            assert location is not None, ('Tail tunnel visible', side, x_offset, z_offset)
print('Tail aperture: 121 rays per side PASS', flush=True)

pose_buffer = np.empty(3 * len(merged.data.vertices), dtype=np.float32)
def local_faces(faces):
    indices, local = np.unique(faces, return_inverse=True)
    return indices, local.reshape(-1,3).tolist()

def posed_tree(points, region):
    indices, faces = region
    return BVHTree.FromPolygons(points[indices].tolist(), faces, all_triangles=True)

sleep_regions = {side: (local_faces(hand), local_faces(leg))
                 for side, (hand, leg) in sleep_surfaces.items()}
for profile, hand_scale in [('compact', (.95, .94, .98)),
                            ('neutral', (1, 1, 1)),
                            ('broad', (1.07, 1.02, 1.06))]:
    lowest_hand = float('inf')
    radius = 0
    for name in ['Hearthling_CuriousIdle', 'Hearthling_Walk', 'Hearthling_Sleep']:
        rig.animation_data.action = next(a for a in bpy.data.actions if a.name.startswith(name))
        subdivisions = 4 if 'Sleep' in name else 1
        for sample in range(72 * subdivisions + 1):
            frame = 1 + sample / subdivisions
            scene.frame_set(int(frame), subframe=frame % 1)
            for side in ['L', 'R']:
                rig.pose.bones['hand.' + side].scale *= Vector(hand_scale)
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()
            evaluated = merged.evaluated_get(deps)
            evaluated.data.vertices.foreach_get('co', pose_buffer)
            world = np.asarray(evaluated.matrix_world)
            points = pose_buffer.reshape(-1,3) @ world[:3,:3].T + world[:3,3]
            low = points[:,2].min()
            support = points[indices['feet'],2].min()
            if 'Sleep' in name:
                support = min(support, points[indices['hindquarters'],2].min())
                for side, (hand_faces, leg_faces) in sleep_regions.items():
                    assert not posed_tree(points, hand_faces).overlap(posed_tree(points, leg_faces)), (
                        profile, name, frame, side, 'Hand intersects folded knee/thigh')
            hand = points[indices['hands'],2].min()
            ear = points[indices['ears'],2].min()
            assert abs(low) < .03 and support <= low + .01, (profile, name, frame, low, support)
            assert hand > low + .05 and ear > low + .10, (profile, name, frame, hand, ear)
            lowest_hand = min(lowest_hand, hand)
            radius = max(radius, np.linalg.norm(points, axis=1).max())
    # Sampled radius is a quick sanity check only; the separate skin-bounds
    # regression proves the conservative runtime envelope under its assumptions.
    assert radius < 3, (profile, radius)
    print(profile, '435 pose/contact samples PASS (including 289 sleep samples)',
          'min hand', lowest_hand,
          'maximum radius', radius, flush=True)
for name in ['Hearthling_CuriousIdle', 'Hearthling_Walk', 'Hearthling_Sleep']:
    rig.animation_data.action = next(a for a in bpy.data.actions if a.name.startswith(name))
    scene.frame_set(7 if 'Walk' in name else 1)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    pts = [o.evaluated_get(deps).matrix_world @ v.co for o in scene.objects
        if o.type == 'MESH' and o.name.startswith('Hearthling')
        for v in o.evaluated_get(deps).data.vertices]
    low = min(p.z for p in pts)
    assert abs(low) < .03, (name, low)
    print(name, 'ground contact', low, flush=True)
    scene.render.filepath = str(OUT / (name + '.png'))
    if '--check-only' not in sys.argv:
        bpy.ops.render.render(write_still=True)
rig.animation_data.action = next(a for a in bpy.data.actions if a.name.startswith('Hearthling_CuriousIdle'))
scene.render.resolution_x = scene.render.resolution_y = 900
for name, position, frame in [('face-front', (0,-6,1.82), 1),
                              ('face-three-quarter', (2.8,-6,2.2), 1),
                              ('face-half-blink', (0,-6,1.82), 26),
                              ('face-blink', (0,-6,1.82), 28)]:
    scene.frame_set(frame)
    camera.location = position
    camera.rotation_euler = (Vector((0,0,1.73))-camera.location).to_track_quat('-Z','Y').to_euler()
    camera.data.ortho_scale = 1.85
    scene.render.filepath = str(OUT / (name + '.png'))
    if '--check-only' not in sys.argv:
        bpy.ops.render.render(write_still=True)
    if name in ['face-front','face-blink']:
        deps=bpy.context.evaluated_depsgraph_get()
        for side in ['L','R']:
            merged=bpy.data.objects['Hearthling_Runtime'].evaluated_get(deps)
            eye_indices={i for p in merged.data.polygons
                if 'spherical eyes' in merged.data.materials[p.material_index].name for i in p.vertices}
            points=[merged.matrix_world@merged.data.vertices[i].co for i in eye_indices]
            points=[p for p in points if (p.x<0)==(side=='L')]
            center=Vector([(min(p[k] for p in points)+max(p[k] for p in points))/2 for k in range(3)])
            hit,_,_,face,ob,_=scene.ray_cast(deps,camera.location,(center-camera.location).normalized())
            def is_eye(ob,face):
                material = ob.data.materials[ob.data.polygons[face].material_index].name
                return 'spherical eyes' in material or 'Hearthling | cornea' in material
            assert hit and is_eye(ob,face)==(name=='face-front'), (name,side,'incorrect eye occlusion')
            if name=='face-blink':
                for dx in [-.085,0,.085]:
                    for dz in [-.040,0,.040]:
                        point=center+Vector((dx,0,dz))
                        hit,_,_,face,ob,_=scene.ray_cast(deps,camera.location,(point-camera.location).normalized())
                        assert hit and not is_eye(ob,face), (name,side,dx,dz,'exposed globe')
        print(name,'eye visibility PASS',flush=True)
scene.render.resolution_x = scene.render.resolution_y = 600
for profile, hand_scale, clip, frame in [
    ('compact-idle', (.95, .94, .98), 'Hearthling_CuriousIdle', 1),
    ('broad-walk', (1.07, 1.02, 1.06), 'Hearthling_Walk', 7),
    ('broad-sleep', (1.07, 1.02, 1.06), 'Hearthling_Sleep', 1),
]:
    rig.animation_data.action = next(a for a in bpy.data.actions if a.name.startswith(clip))
    scene.frame_set(frame)
    for side in ['L', 'R']:
        rig.pose.bones['hand.' + side].scale *= Vector(hand_scale)
    bpy.context.view_layer.update()
    wrist = rig.matrix_world @ rig.pose.bones['hand.L'].head
    target = wrist + Vector((0, -.025, -.045))
    camera.location = target + Vector((-.8, -2, -.35))
    camera.location.z = max(.15, camera.location.z)
    camera.rotation_euler = (target - camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.ortho_scale = .56
    scene.render.filepath = str(OUT / ('paw-' + profile + '.png'))
    if '--check-only' not in sys.argv:
        bpy.ops.render.render(write_still=True)
print('SHIPPING_GLB_RENDER_CHECK_COMPLETE', flush=True)

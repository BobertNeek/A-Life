"""Turn a Ferracotta-generated GLB into a self-contained, poseable .blend."""
import sys
import bpy

source, output = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
# Some Blender versions create a hidden helper sphere per armature.
# Suppress those widgets and keep the editable stick skeleton instead.
options = {"filepath": source}
if "disable_bone_shape" in bpy.ops.import_scene.gltf.get_rna_type().properties:
    options["disable_bone_shape"] = True
bpy.ops.import_scene.gltf(**options)
scene = bpy.context.scene
actors = [o for o in scene.objects if o.type == "ARMATURE"]
pieces = [o for o in scene.objects if o.type == "MESH" and o.visible_get()]
if len(actors) != 1 or not pieces:
    raise RuntimeError("The GLB did not yield a rigged creature")
rig = actors[0]
rig.name = "Ferracotta Rig"
rig.data.display_type = "STICK"
rig.show_in_front = False

# Make independent animation clips available in the Action Editor. Leave the
# creature in bind pose so a pose edit is not overwritten while scrubbing.
for action in bpy.data.actions:
    action.use_fake_user = True
if rig.animation_data:
    rig.animation_data.action = None
    for track in rig.animation_data.nla_tracks:
        track.mute = True
for bone in rig.pose.bones:
    bone.matrix_basis.identity()
for part in pieces:
    if not part.find_armature():
        raise RuntimeError("No armature on " + part.name)
    if not part.data.color_attributes:
        raise RuntimeError("Missing color attribute on " + part.name)
    part.data.color_attributes.active_color = part.data.color_attributes[0]
    for mod in part.modifiers:
        if mod.type == "ARMATURE":
            mod.use_deform_preserve_volume = True

scene.frame_start = 1
scene.frame_end = max([24] + [int(a.frame_range.y + 1) for a in bpy.data.actions])
scene.frame_set(1)
bpy.ops.object.select_all(action="DESELECT")
body = next((o for o in pieces if o.name == "Body"), pieces[0])
body.select_set(True)
bpy.context.view_layer.objects.active = body
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.shading.type = "SOLID"
            space.shading.color_type = "VERTEX"
            space.overlay.show_relationship_lines = False
            space.region_3d.view_distance = 2.9
            space.region_3d.view_location = (0, 0, 0.65)
bpy.ops.wm.save_as_mainfile(filepath=output, check_existing=False, compress=True)

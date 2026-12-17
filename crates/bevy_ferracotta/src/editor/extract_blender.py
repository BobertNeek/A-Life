"""Read a trusted model in a disposable background process. No scene is saved."""
import json
import math
import os
import sys
import bpy

SOURCE, OUTPUT, BUDGET = sys.argv[sys.argv.index("--") + 1:]
BUDGET = int(BUDGET)


def open_source():
    kind = os.path.splitext(SOURCE)[1].lower()
    if kind == ".blend":
        bpy.ops.wm.open_mainfile(filepath=SOURCE, load_ui=False, use_scripts=False)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if kind in {".glb", ".gltf"}:
        options = {"filepath": SOURCE}
        if "disable_bone_shape" in bpy.ops.import_scene.gltf.get_rna_type().properties:
            options["disable_bone_shape"] = True
        bpy.ops.import_scene.gltf(**options)
        # The glTF importer can activate the first animation, baking a
        # walk cycle into the editable geometry. A native .blend above
        # still evaluates exactly as its author saved it.
        for obj in bpy.context.scene.objects:
            if obj.type == "ARMATURE" and obj.animation_data:
                obj.data.pose_position = "REST"
        bpy.context.view_layer.update()
    elif kind == ".obj":
        bpy.ops.wm.obj_import(filepath=SOURCE)
    elif kind == ".fbx":
        bpy.ops.import_scene.fbx(filepath=SOURCE, use_anim=False)
    else:
        raise ValueError("Choose a Blender, glTF, OBJ or FBX model")


def srgb(rgb):
    def channel(c):
        c = min(1.0, max(0.0, c))
        return round((12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055) * 255)
    return tuple(channel(c) for c in rgb[:3])


def pigment(mat):
    # Unsupported node networks fall back to the material's viewport color.
    if not mat:
        return (235, 229, 216), None
    color = mat.diffuse_color
    image = None
    if mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                base = node.inputs.get("Base Color")
                if base:
                    color = base.default_value
                    if base.links and base.links[0].from_node.type == "TEX_IMAGE":
                        image = base.links[0].from_node.image
                break
    if image and image.size[0] and image.size[1] and image.size[0]*image.size[1] <= 4096**2:
        return srgb(color), image
    return srgb(color), None


def sample(image, uv):
    w, h = image.size
    start = ((int(uv.y % 1 * h) % h) * w + (int(uv.x % 1 * w) % w)) * image.channels
    return srgb(image.pixels[start:start + 3])


def extract(name, mesh, transform, group_names):
    mesh.calc_loop_triangles()
    mirrored = transform.to_3x3().determinant() < 0
    materials = [pigment(m) for m in mesh.materials]
    uv = mesh.uv_layers.active
    paint = mesh.color_attributes.active_color
    indices, positions, colors, triangles = {}, [], [], []
    # Compact per-triangle labels keep a one-piece sculpt welded in Rust.
    # A named group wins over a material. A partial group leaves the rest
    # of the body available as a neutral, unassigned core.
    labels = [""]
    assignments = []
    names = {}
    def label_for(tri):
        if group_names:
            weights = {}
            for vertex in tri.vertices:
                for group in mesh.vertices[vertex].groups:
                    if group.group < len(group_names):
                        weights[group.group] = weights.get(group.group, 0.) + group.weight
            if weights:
                best = max(weights, key=weights.get)
                if weights[best] >= 1.0:
                    return group_names[best]
            return ""
        if len(materials) > 1 and tri.material_index < len(mesh.materials):
            material = mesh.materials[tri.material_index]
            if material:
                return material.name
        return ""
    for tri in mesh.loop_triangles:
        if tri.area <= 1e-15:
            continue
        shade, image = materials[tri.material_index] if tri.material_index < len(materials) else ((235, 229, 216), None)
        polygon = []
        for vertex, loop in zip(tri.vertices, tri.loops):
            rgb = shade
            if paint and paint.domain in {'POINT', 'CORNER'}:
                rgb = srgb(paint.data[loop if paint.domain == 'CORNER' else vertex].color)
            elif image and uv and image.channels >= 3:
                rgb = sample(image, uv.data[loop].uv)
            # Split real material boundaries while keeping smooth normals.
            key = (vertex, tri.material_index)
            if key not in indices:
                indices[key] = len(positions)
                x, y, z = transform @ mesh.vertices[vertex].co
                if not all(map(math.isfinite, (x, y, z))):
                    raise ValueError("The model has non-finite coordinates")
                # A character looking toward Blender -Y faces Ferracotta -Z.
                positions.append((-x, z, y))
                colors.append(rgb)
            polygon.append(indices[key])
        triangles.append(polygon[::-1] if mirrored else polygon)
        label = label_for(tri)
        if label and label not in names:
            names[label] = len(labels)
            labels.append(label)
        assignments.append(names.get(label, 0))
    if not triangles:
        return None
    return name, {"vertices": positions, "triangles": triangles, "colors": colors}, (labels, assignments if names else [])


def main():
    open_source()
    graph = bpy.context.evaluated_depsgraph_get()
    objects = []
    for obj in bpy.context.scene.objects:
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"} or not obj.visible_get() or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(graph)
        data = evaluated.to_mesh()
        if data is not None and len(data.polygons):
            objects.append((obj, len(data.vertices)))
        evaluated.to_mesh_clear()
    if not objects:
        raise ValueError("No visible mesh objects found in the active scene")
    count = sum(n for _, n in objects)
    ratio = 1.0 if count <= BUDGET else (BUDGET * 0.90) / count
    result = []
    for obj, size in objects:
        evaluated = obj.evaluated_get(graph)
        transform = evaluated.matrix_world.copy()
        if ratio < 1.0 and size > 64:
            # Decimate an evaluated copy, never the artist's object or file.
            data = bpy.data.meshes.new_from_object(evaluated, depsgraph=graph)
            proxy = bpy.data.objects.new("FerracottaTransfer", data)
            bpy.context.scene.collection.objects.link(proxy)
            modifier = proxy.modifiers.new(name="Transfer resolution", type="DECIMATE")
            modifier.ratio = max(ratio, 36 / size)
            modifier.use_collapse_triangulate = True
            graph.update()
            evaluated = proxy.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            entry = extract(obj.name, mesh, transform, [group.name for group in obj.vertex_groups])
            if entry:
                result.append(entry)
        finally:
            evaluated.to_mesh_clear()
    if not result:
        raise ValueError("All faces in the model have zero area")
    if sum(len(d["vertices"]) for _, d, _ in result) > BUDGET:
        raise ValueError("Too many material seams. Simplify the visible model or join materials")
    with open(OUTPUT, "x", encoding="utf-8") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()

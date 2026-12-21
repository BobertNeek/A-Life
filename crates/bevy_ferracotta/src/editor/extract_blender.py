"""Read a trusted model in a disposable background process. No scene is saved."""
from array import array
from functools import lru_cache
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


def valid_image(image):
    return image and image.size[0] and image.size[1] and image.size[0] * image.size[1] <= 4096**2


def cutout_image(mat):
    # Some grooms use ribbons carrying a hair mask. Only follow the
    # Principled alpha input on explicitly named hair materials. A texture on
    # an opaque coat or an unrelated transparency node must not move a mesh.
    if not mat or not mat.node_tree or not any(
        word in mat.name.casefold() for word in ("hair", "fur", "groom", "lashes")
    ):
        return None
    pending = [n.inputs.get("Alpha") for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
    visited = set()
    while pending:
        socket = pending.pop()
        if not socket or not socket.is_linked:
            continue
        link = socket.links[0]
        node = link.from_node
        if node.type == 'TEX_IMAGE' and link.from_socket.name == 'Alpha':
            image = node.image
            if valid_image(image) and image.channels == 4:
                return image
        if node.type in {'MATH', 'REROUTE'} and node not in visited:
            visited.add(node)
            pending.extend(node.inputs)
    return None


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
    if valid_image(image):
        return srgb(color), image
    return srgb(color), None


# A hair ribbon and its alpha mask, or a few material slots, alternate per
# triangle. A one-entry cache would re-read each buffer on every switch.
@lru_cache(maxsize=8)
def pixels(image):
    # Reading even a slice of Image.pixels can copy the entire buffer
    # through RNA. Bulk-transfer one texture at a time.
    values = array("f", [0.0]) * len(image.pixels)
    image.pixels.foreach_get(values)
    return values


def sample(image, uv, shade):
    # Float buffers hold linear values. Byte buffers already hold sRGB.
    w, h = image.size
    channels = image.channels
    if not (math.isfinite(uv.x) and math.isfinite(uv.y)) or channels < 3:
        return shade
    data = pixels(image)
    if len(data) < w * h * channels:
        return shade
    start = ((int(uv.y % 1 * h) % h) * w + (int(uv.x % 1 * w) % w)) * channels
    rgb = data[start:start + 3]
    if image.is_float:
        return srgb(rgb)
    return tuple(round(min(1.0, max(0.0, c)) * 255) for c in rgb)


@lru_cache(maxsize=4096)
def coverage_span(image, u0, u1, v):
    # Convert the covered area of each row to a tapered, solid wisp. A
    # center of mass retains the curve of an off-center tuft. Avoid collapsing
    # clear tips into zero-area triangles.
    w, h = image.size
    data = pixels(image)
    weight, moment = 0.0, 0.0
    row = int(min(1., max(0., v)) * (h - 1)) * w
    for i in range(64):
        t = (i + 0.5) / 64
        column = int((u0 + t * (u1 - u0)) * (w - 1))
        alpha = data[4 * (row + column) + 3]
        weight += alpha
        moment += alpha * t
    radius = min(0.5, max(0.018, weight / 128))
    center = moment / weight if weight > 0.01 else 0.5
    center = min(1. - radius, max(radius, center))
    return center - radius, center + radius


def groom_positions(mesh, uv):
    if not uv:
        return {}
    masks = {i: mask for i, m in enumerate(mesh.materials) if (mask := cutout_image(m))}
    if not masks:
        return {}
    # An edge must span the entire U width of a strip. Leave UV islands
    # with interior columns, sheared quads and other topology untouched.
    rows = {}
    for p in mesh.polygons:
        slot = p.material_index
        if slot not in masks or p.loop_total != 4:
            continue
        corners = [(mesh.loops[i].vertex_index, uv.data[i].uv) for i in p.loop_indices]
        for (a, start), (b, end) in zip(corners, corners[1:] + corners[:1]):
            if abs(start.y - end.y) > 1.e-5 or abs(start.x - end.x) < 1.e-5:
                continue
            if start.x > end.x:
                a, b, start, end = b, a, end, start
            if not (0. <= start.x < end.x <= 1. and 0. <= start.y <= 1.):
                continue
            row = (a, b, start.x, end.x, start.y)
            for k in [(a, slot), (b, slot)]:
                if rows.setdefault(k, row) != row:
                    rows[k] = None
    positions = {}
    for (vertex, slot), row in rows.items():
        if row is None:
            continue
        a, b, u0, u1, v = row
        if vertex != a or rows.get((b, slot)) != row:
            continue
        lo, hi = coverage_span(masks[slot], u0, u1, v)
        left, right = mesh.vertices[a].co, mesh.vertices[b].co
        positions[(a, slot)] = left.lerp(right, lo)
        positions[(b, slot)] = left.lerp(right, hi)
    return positions


def extract(name, mesh, transform, group_names):
    mesh.calc_loop_triangles()
    mirrored = transform.to_3x3().determinant() < 0
    materials = [pigment(m) for m in mesh.materials]
    uv = mesh.uv_layers.active
    groom = groom_positions(mesh, uv)
    paint = mesh.color_attributes.active_color
    if paint and paint.domain in {'POINT', 'CORNER'}:
        rgba = array("f", [0.0]) * (4 * len(paint.data))
        paint.data.foreach_get("color", rgba)
    indices, positions, colors, triangles = {}, [], [], []
    # Compact per-triangle labels keep a one-piece sculpt welded in Rust.
    # A named group wins over a material. A partial group leaves the rest
    # of the body available as a neutral, unassigned core.
    labels = [""]
    assignments = []
    names = {}
    # Only finite, positive weights count. Helper groups that carry no
    # weight (Pin, Mask, ...) must not hide material names.
    def group_weights(tri):
        weights = {}
        for vertex in tri.vertices:
            for group in mesh.vertices[vertex].groups:
                w = group.weight
                if 0 <= group.group < len(group_names) and math.isfinite(w) and w > 0.:
                    weights[group.group] = weights.get(group.group, 0.) + w
        return weights
    use_groups = bool(group_names) and any(group_weights(tri) for tri in mesh.loop_triangles)
    def label_for(tri):
        if use_groups:
            weights = group_weights(tri)
            if weights:
                # Deterministic: highest weight, then lowest group index.
                best = max(weights, key=lambda g: (weights[g], -g))
                # A group must cover the triangle on average, not through one
                # borderline vertex.
                top = weights[best]
                if top >= 1.5 or (top >= 1.0 and 2 * top > sum(weights.values())):
                    return group_names[best]
            return ""
        if len(materials) > 1 and 0 <= tri.material_index < len(mesh.materials):
            material = mesh.materials[tri.material_index]
            if material:
                return material.name
        return ""
    for tri in mesh.loop_triangles:
        if tri.area <= 1e-15:
            continue
        shade, image = materials[tri.material_index] if 0 <= tri.material_index < len(materials) else ((235, 229, 216), None)
        polygon = []
        for vertex, loop in zip(tri.vertices, tri.loops):
            # Split material boundaries. Evaluate the pigment once for
            # each exported vertex instead of once per incident face.
            corner = (vertex, tri.material_index)
            if image and uv and image.channels >= 3:
                key = (*corner, *uv.data[loop].uv)
            elif paint and paint.domain == 'CORNER':
                key = (*corner, *srgb(rgba[4 * loop:4 * loop + 3]))
            else:
                key = corner
            if key not in indices:
                rgb = shade
                if image and uv and image.channels >= 3:
                    # An explicitly connected base-color texture takes
                    # precedence over unrelated vertex masks on the mesh.
                    rgb = sample(image, uv.data[loop].uv, shade)
                elif paint and paint.domain in {'POINT', 'CORNER'}:
                    start = 4 * (loop if paint.domain == 'CORNER' else vertex)
                    rgb = srgb(rgba[start:start + 3])
                indices[key] = len(positions)
                x, y, z = transform @ groom.get(corner, mesh.vertices[vertex].co)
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

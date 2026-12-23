"""Render the care bar's fired-clay relief tiles with Blender 5.2.

blender -b --factory-startup --python-exit-code 1 -P scripts/build_care_keys.py
Optional -- food toy ... restricts renders to the named keys.
The images are orthographic Cycles renders. Layers are separate editable meshes.
"""
import math
from math import cos, sin, pi
from pathlib import Path
import sys

import bpy
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "assets/ui/ceramic"
ART.mkdir(exist_ok=True, parents=True)
EDIT = ROOT / "target/care-keys"
EDIT.mkdir(exist_ok=True, parents=True)
TAU = 2 * pi
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 16
scene.cycles.max_bounces = 4
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = 192
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.world = bpy.data.worlds.new("Workshop")
scene.world.color = (.22, .18, .16)


def clay(name, value, rough=.55, metal=.0, tooth=.15):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    mat.diffuse_color = (*[((v/255+.055)/1.055)**2.4 for v in bytes.fromhex(value)], 1.)
    bs.inputs["Base Color"].default_value = mat.diffuse_color
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Roughness"].default_value = rough
    noise = mat.node_tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 46
    noise.inputs["Detail"].default_value = 2
    bump = mat.node_tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = tooth
    bump.inputs["Distance"].default_value = .04
    mat.node_tree.links.new(noise.outputs[0], bump.inputs["Height"])
    mat.node_tree.links.new(bump.outputs[0], bs.inputs["Normal"])
    return mat


biscuit = clay("Biscuit", "f5cb88", .48)
slip = clay("Copper red", "e7663c")
rust = clay("Sienna", "cc592b")
umber = clay("Nut brown", "6b3020")
buff = clay("Honey", "f9ae46", .42)
cream = clay("Ivory", "ffe9b4", .45)
teal = clay("Teal", "269a9e", .28, .02, .08)
celadon = clay("Celadon", "8cb499", .4)
leaf = clay("Leaf", "91b635", .48)
lime = clay("Willow", "c7d660")
gold = clay("Gilt", "efb65d", .29, .42)
soot = clay("Cinder", "1b1216", .45)
rim = clay("Rubbed copper", "9c6042", .34, .29)
tile = clay("Glazed iron", "3f2b2b", .42, 0., .21)
tan = clay("Saddle", "b95d2f", .56, 0., .22)
blue = clay("Lagoon", "5ab8d5", .25)
objects = []


def finish(o, m, name=None):
    o.data.materials.append(m)
    o.name = name or m.name + " relief"
    for f in o.data.polygons:
        f.use_smooth = True
    objects.append(o)
    return o


def orb(x, y, z, a, b, h, m, roll=0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, location=(x, y, z))
    o = bpy.context.object
    o.scale = (a, b, h)
    o.rotation_euler.z = roll
    return finish(o, m)


def block(x, y, z, w, h, d, m, r=.10, roll=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z))
    o = bpy.context.object
    o.scale = (w, h, d)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.rotation_euler.z = roll
    bevel = o.modifiers.new("Rounded edge", "BEVEL")
    bevel.width = r
    bevel.segments = 7
    bevel.harden_normals = True
    o.modifiers.new("Planes", "WEIGHTED_NORMAL")
    return finish(o, m)


def mesh(name, verts, faces, mat):
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.update()
    o = bpy.data.objects.new(name, data)
    scene.collection.objects.link(o)
    return finish(o, mat, name)


def cord(points, radius, m, end=True):
    c = bpy.data.curves.new("Slip trail", "CURVE")
    c.dimensions, c.resolution_u = "3D", 12
    c.bevel_depth, c.bevel_resolution = radius, 4
    path = c.splines.new("BEZIER")
    path.bezier_points.add(len(points)-1)
    for pt, pos in zip(path.bezier_points, points):
        pt.co = pos[:3]
        pt.handle_left_type = pt.handle_right_type = "AUTO"
        pt.radius = pos[3] if len(pos) > 3 else 1.
    o = bpy.data.objects.new(m.name + " line", c)
    scene.collection.objects.link(o)
    c.materials.append(m)
    objects.append(o)
    if end:
        for p in (points[0], points[-1]):
            r = radius * (p[3] if len(p) > 3 else 1.)
            orb(*p[:3], r, r, r, m)
    return o


def finger(points, r, mat):
    cord([(x, y, .24) for x, y in points], r, mat)


def leaf_shape(x, y, z, length, width, angle, m=leaf):
    rot = Euler((0, 0, angle)).to_matrix()

    def p(a, b=0., lift=0.):
        fold = sin(pi*a)
        pt = rot @ Vector((a*length, b*width*(fold+.015), .085*fold*(1.-.56*abs(b)) + lift))
        return (x+pt.x, y+pt.y, z+pt.z)
    verts = [p(i/16., j/4.) for i in range(17) for j in range(-4, 5)]
    faces = [(i, i+9, i+10, i+1) for i in range(16*9) if i % 9 != 8]
    o = mesh("Folded leaf", verts, faces, m)
    o.modifiers.new("Leaf underside", "SOLIDIFY").thickness = .042
    o.modifiers.new("Rounded edge", "BEVEL").width = .01
    cord([p(t, 0., .002) for t in (.0, .3, .6, .9)], .014, lime)


def pet():
    orb(0., -.225, .217, .454, .457, .178, biscuit)
    block(.04, -.562, .195, .64, .322, .30, biscuit, .139)
    for i, (length, spread) in enumerate(((.527, -.052), (.711, -.014), (.61, .037), (.382, .095))):
        x = -.322+i*.225
        finger([(x, -.224), (x+spread*.48, .166), (x+spread, length)], .104 if i < 3 else .095, biscuit)
    cord([(-.167, -.423, .25, 1.38), (-.463, -.21, .27, 1.14), (-.631, .075, .24, .91)], .13, biscuit)


def approve(yes):
    m = buff if yes else slip
    k = 1 if yes else -1
    block(-.516, -.185*k, .168, .305, .62, .314, m, .144)
    orb(-.05, -.155*k, .207, .508, .444, .196, m)
    cord([(-.264, .0, .23, 1.31), (-.046, .31*k, .239), (.012, .52*k, .24),
          (-.04, .641*k, .231, .83)], .153, m)
    for i in range(4):
        y = (.116-.207*i)*k
        block(.322-.043*i, y, .282, .82-i*.048, .254, .278, m, .125)
    block(-.491, -.18*k, .349, .048, .49, .066, gold, .023)


def tap():
    orb(.293, -.26, .225, .34, .33, .193, slip)
    block(.472, -.535, .2, .455, .328, .306, slip, .143, .59)
    for i, (x, y) in enumerate(((-.228, .285), (-.01, .345), (.329, .097), (.491, -.018))):
        finger([(x+.236, y-.45), (x, y)], .099 if i < 2 else .085, slip)
    finger([(.112, -.496), (-.16, -.238)], .114, slip)
    for i in range(4):
        t = .98+i*.73
        points = [(-.27 + d*cos(t), .29 + d*sin(t), .20) for d in (.26, .46)]
        cord(points, .051, buff)


def apple(pear=False):
    contour = [(-.629,.018),(-.66,.23),(-.57,.399),(-.39,.49),(-.17,.56),
               (.045,.586),(.24,.51),(.324,.358),(.335,.217),(.25,.072),(.223,.014)]
    if pear:
        contour = [(-.642,.02),(-.662,.205),(-.578,.367),(-.401,.474),(-.213,.481),
                   (-.018,.395),(.192,.268),(.386,.22),(.47,.134),(.477,.04),(.445,.01)]
    pts, faces = [], []
    for i, (y, r) in enumerate(contour):
        for j in range(48):
            a = j*TAU/48
            d = r * (1. + .044*cos(5*a))
            pts.append((d*cos(a)-.04, y+.022*sin(5*a), .324+d*.584*sin(a)))
            q = i*48+j
            n = i*48+(j+1)%48
            if i:
                faces.append((q-48, q, n, n-48))
    o = mesh("Lantern pear" if pear else "Orchard apple", pts, faces, buff if pear else rust)
    o.modifiers.new("Polished curve", "SUBSURF").render_levels = 2
    cord([(-.041,.222,.37),(-.05,.48,.376),(-.144,.688,.38)], .054, umber)
    leaf_shape(-.038,.392,.45,.725,.157,.44)


def ball(roll=False, clay_ball=False):
    # Inlaid bands turn around a single spherical centre, including the back.
    rot = Euler((.3,.63,-.52 if roll else .65)).to_matrix()
    x, y, r = (.083, .079, .576) if roll else (0., 0., .674)
    orb(x, y, .37, r, r, r*.61, rust if clay_ball else teal)
    for i in range(4):
        verts, faces = [], []
        for j in range(41):
            a = .017 + (pi-.034)*j/40.
            for k in range(10):
                t = i*pi/2 + k*.089 + .53*cos(a)
                v = rot @ Vector((sin(a)*cos(t), sin(a)*sin(t), cos(a)))
                verts.append((x+v.x*(r+.009),y+v.y*(r+.009),.37+v.z*(r*.61+.009)))
                n = j*10 + k
                if k and j:
                    faces.append((n-11, n-1, n, n-10))
        mesh("Slip spiral", verts, faces, biscuit if clay_ball else buff)
    if roll:
        for x0, y0, d in ((-.736,-.328,.241),(-.614,-.574,.432),(-.297,-.737,.495)):
            cord([(x0,y0,.151),(x0+d,y0,.151)], .036, cream)

def speak():
    orb(0., .075, .21, .736, .527, .23, celadon, .084)
    cord([(-.261, -.209, .195, 1.), (-.345, -.462, .167, .606),
          (-.559, -.669, .122, .092)], .218, celadon)
    for x in (-.355, 0., .355):
        orb(x, .084 + .074*x, .452-.28*x*x, .098, .098, .079, cream)


def satchel():
    cord([(-.546,.05,.093),(-.419,.49,.097),(-.011,.648,.103),
          (.391,.706,.104),(.562,.524,.118),(.462,.156,.122)], .068, tan)
    block(0., -.12, .192, 1.347, 1.064, .437, umber, .216)
    block(0., -.143, .32, 1.321, 1.012, .314, tan, .151)
    block(0., .159, .472, 1.316, .58, .276, tan, .133)
    cord([(-.581,.223,.6),(-.545,.023,.606),(-.364,-.035,.61),
          (.364,-.035,.61),(.545,.023,.606),(.581,.223,.6)], .015, buff)
    block(0., -.153, .602, .263, .694, .154, umber, .075)
    block(0., -.134, .688, .372, .342, .162, gold, .08)
    block(0., -.13, .746, .217, .199, .059, umber, .028)
    block(0., -.062, .783, .059, .184, .053, gold, .024)
    orb(0., -.378, .685, .033, .033, .024, gold)


def plant(action="sow"):
    if action == "water":
        cord([(0.,-.151,.251,1.),(0.,.177,.26,.713),(0.,.683,.124,.048)], .438, blue)
        orb(-.195, -.159, .649, .057, .141, .04, cream, -.19)
        return
    if action in ("pick","offer"):
        apple(True)
        if action == "offer":
            cord([(-.683,-.362,.34),(-.29,-.663,.44),(.22,-.698,.44),(.62,-.41,.416)],.089,biscuit)
        else:
            cord([(-.664,.442,.216),(-.664,.051,.216)], .041, biscuit)
            cord([(-.829,.186,.214),(-.665,.004,.214),(-.511,.189,.216)], .041,biscuit)
        return
    cord([(0.,-.481,.174),(-.056,.008,.18),(.026,.29,.173)],.058,leaf)
    leaf_shape(-.028,.063,.214,.816,.214,.87,leaf)
    leaf_shape(-.038,-.086,.177,.755,.211,2.445,celadon)
    orb(-.023, -.508, .167, .539, .182, .129, tan)
    orb(.211, -.437, .224, .218, .115, .112, buff)
    if action == "watch":
        orb(-.43,.523,.19,.208,.208,.133,buff)
        for i in range(4):
            t = i*pi*.5
            cord([(-.43+d*cos(t),.523+d*sin(t),.151) for d in (.28,.365)],.03,buff)
    if action == "return":
        cord([(.627, -.21, .369),(.583,-.483,.361),(.358,-.686,.361),(-.148,-.724,.361)],.06,cream)
        cord([(.035,-.528,.381),(-.185,-.724,.381),(.027,-.838,.381)],.057,cream)


def tool():
    cord([(-.48,-.572,.194),(.356,.401,.183)],.098,tan)
    cord([(.02,.021,.233),(.324,.398,.221)],.104,gold)
    block(.326,.312,.221,.816,.507,.438,teal,.14,-.72)
    for x in (-.338,.338):
        block(.326+cos(.72)*x,.312-sin(.72)*x,.229,.078,.526,.45,gold,.033,-.72)


def base():
    # Rounded square built in courses. Bronze edge visible along the
    # polished ridge alone, with a second shadow line behind the bevel.
    rings = [(.96,-.45),(.996,-.35),(.999,-.18),(.978,-.115),(.948,-.074),
             (.921,-.059),(.893,-.053),(.863,-.06),(.834,-.086),(.792,-.101),
             (.691,-.097),(.42,-.087),(.01,-.08)]
    verts, faces = [], []
    for j, (r, h) in enumerate(rings):
        for k in range(96):
            t = TAU*k/96
            x,y = cos(t),sin(t)
            s = (abs(x)**6+abs(y)**6)**(-1/6)
            verts.append((r*x*s, r*y*s, h))
            if j:
                i = j*96+k
                n = j*96+(k+1)%96
                faces.append((i-96, n-96, n, i))
    o = mesh("Cushion key", verts, faces, tile)
    o.data.materials.append(rim)
    o.data.materials.append(soot)
    for face in o.data.polygons:
        layer = face.index//96
        face.material_index = 2 if layer < 3 else (1 if layer == 4 else 0)
    o.modifiers.new("Burnish", "SUBSURF").render_levels = 2


def setup():
    bpy.ops.object.camera_add(location=(0.,0.,7.))
    cam = scene.camera = bpy.context.object
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2.
    for x,y,z,power,size,color in [(-2., 3., 3.8, 294, 2.6, (1., .857, .648)),
                                   (3.4, .98, 2.7, 97, 3.7, (.79, .883, 1.)),
                                   (.3, -1.6, 3.9, 34, 3., (1., .68, .48))]:
        bpy.ops.object.light_add(type="AREA", location=(x, y, z))
        lamp = bpy.context.object
        lamp.data.energy = power
        lamp.data.size = size
        lamp.data.color = color
        lamp.rotation_euler = (-lamp.location).to_track_quat("-Z", "Y").to_euler()


setup()
base()
objects.clear()
keys = {"food": apple, "touch": pet, "toy": ball, "praise": lambda: approve(True),
        "scold": lambda: approve(False), "slap": tap, "speech": speak, "satchel": satchel,
        "roll": lambda: ball(True), "clay": lambda: ball(clay_ball=True), "tool": tool}
for k in ("sow", "water", "watch", "pick", "offer", "return"):
    keys[k] = lambda name=k: plant(name)
selection = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
for name, build in keys.items():
    if selection and name not in selection:
        continue
    build()
    group = bpy.data.collections.new(name)
    scene.collection.children.link(group)
    for o in objects:
        group.objects.link(o)
        scene.collection.objects.unlink(o)
    scene.render.filepath = str(ART / (name+".png"))
    bpy.ops.render.render(write_still=True)
    group.hide_render = group.hide_viewport = True
    objects.clear()
if not selection:
    bpy.data.collections["food"].hide_viewport = bpy.data.collections["food"].hide_render = False
    bpy.ops.wm.save_as_mainfile(filepath=str(EDIT / "care-keys.blend"), compress=True)

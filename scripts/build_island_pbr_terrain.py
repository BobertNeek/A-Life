"""Geographic pigment, contact materials and matched terrain LOD colour."""

import json
from functools import lru_cache

import numpy as np
from build_island_pbr import ASSETS, ISLAND, Finish, sample_grid
from build_island_v2 import sculpt, smooth
from build_island_v2_mesh import linear, paths
from PIL import Image
from scipy import ndimage as nd

SLOTS = (
    ("turf",) * 4
    + ("loam",) * 2
    + ("rock",) * 3
    + ("mineral",) * 3
    + ("wet",) * 2
    + ("sand",) * 2
)
BASE_ROUGH = {
    "turf": 0.85,
    "loam": 0.76,
    "rock": 0.62,
    "mineral": 0.65,
    "wet": 0.31,
    "sand": 0.86,
}
OUT = ASSETS / ISLAND / "geology"


@lru_cache(None)
def field_tiles():
    photo = np.asarray(
        Image.open(ASSETS / ISLAND / "source/pbr-field-study.jpg").convert("RGB"),
        np.float32,
    )
    n = len(photo) // 2
    return [
        photo[r * n + 4 : (r + 1) * n - 4, c * n + 4 : (c + 1) * n - 4]
        for r, c in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]


def draw(tex, u, v):
    return np.stack(
        [
            nd.map_coordinates(tex[:, :, k], [v, u], order=1, mode="mirror")
            for k in range(3)
        ],
        axis=-1,
    )


def atlas():
    # Six substrates in sixteen cells. Every edge carries the same continuous
    # micrograin. Tile interiors and their offsets vary across the heightfield.
    rng = np.random.default_rng(2503)
    size = 256
    y, x = np.mgrid[:size, :size]
    border = np.minimum.reduce([x, y, 255 - x, 255 - y])
    blend = smooth(8, 25, border)
    carrier = nd.gaussian_filter(rng.normal(size=(247, 247)), 2.5, mode="wrap")
    carrier = (
        carrier
        + carrier.T
        + carrier[(-y[:247, :247]) % 247, (-x[:247, :247]) % 247]
        + carrier.T[(-y[:247, :247]) % 247, (-x[:247, :247]) % 247]
    ) / 4
    carrier = (carrier + carrier[:, (-np.arange(247)) % 247]) / 2
    carrier = carrier[(y - 4) % 247, (x - 4) % 247]
    carrier /= carrier.std()
    output = [np.zeros((1024, 1024, 3), np.uint8) for _ in range(3)]
    averages = []
    for i, kind in enumerate(SLOTS):
        tile = field_tiles()[
            {"turf": 0, "loam": 1, "rock": 2, "mineral": 3, "wet": 1, "sand": 1}[kind]
        ]
        scale = {
            "turf": 2.55,
            "loam": 2.4,
            "rock": 1.5,
            "mineral": 1.23,
            "wet": 1.45,
            "sand": 3.45,
        }[kind]
        # Rotated patches for organic surfaces; mineral laminations follow contour.
        angle = (
            rng.uniform(-0.24, 0.24)
            if kind in ("rock", "mineral")
            else rng.uniform(0, 6.28)
        )
        u = (x * np.cos(angle) - y * np.sin(angle)) * scale + rng.integers(50, 450)
        v = (x * np.sin(angle) + y * np.cos(angle)) * scale + rng.integers(50, 450)
        rgb = draw(tile, u, v)
        log = np.log(12 + rgb @ [0.27, 0.58, 0.15])
        band = log - nd.gaussian_filter(log, 24)
        grain = band * 0.75 + 0.25 * (log - log.mean())
        if kind == "sand":
            grain = 0.42 * grain + 0.025 * carrier
        if kind == "mineral":
            grain *= 0.65
        grain = grain * blend + 0.042 * carrier * (1 - blend)
        chrome = rgb - rgb.mean(axis=(0, 1))
        dye = 199 * np.exp(0.53 * grain[..., None]) + 0.044 * chrome * blend[..., None]
        height = nd.gaussian_filter(grain, 1.3, mode="wrap")
        dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5
        dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5
        gain = {
            "turf": 2.3,
            "rock": 3.5,
            "loam": 3.1,
            "mineral": 2.8,
            "wet": 3.2,
            "sand": 1.6,
        }[kind]
        gain = 2.4 + blend * (gain - 2.4)
        normal = np.stack((-gain * dx, gain * dy, np.ones_like(dx)), -1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        rough = 0.73 + blend * (BASE_ROUGH[kind] - 0.73 + 0.11 * np.tanh(grain * 2))
        orm = np.stack(
            (1 - 0.22 * np.maximum(0, -np.tanh(grain * 2)), rough, np.zeros_like(y)), -1
        )
        layers = [dye, (normal + 1) * 127.5, orm * 255]
        row, col = divmod(i, 4)
        for arr, layer in zip(output, layers):
            arr[row * 256 : (row + 1) * 256, col * 256 : (col + 1) * 256] = np.uint8(
                np.rint(np.clip(layer, 0, 255))
            )
        averages.append(linear(np.clip(dye, 0, 255) / 255).mean(axis=(0, 1)))
    # Reserve a four-row roughness ramp outside the near UV guard band. Distant
    # meshes interpolate geographic wetness without sampling a minified atlas.
    output[2][-4:, :, 0] = 255
    output[2][-4:, :, 1] = np.rint(np.linspace(0, 255, 1024)).astype(np.uint8)
    # The close shader needs the pigment's luminance, not a second RGB
    # sample. Store it in linear light alongside the normal so filtering and
    # mip generation average light levels. Keep the glTF fallback maps intact.
    luminance = linear(output[0] / 255.0) @ [0.2126, 0.7152, 0.0722]
    output[1] = np.dstack((output[1], np.rint(255 * luminance).astype(np.uint8)))
    for name, im in zip(("close-pigment", "close-normal", "close-roughness"), output):
        Image.fromarray(im).save(OUT / (name + ".png"))
    return np.array(averages)


def masks(src):
    _x, z, h, water, m = sculpt()
    route, _, _ = paths(h, water)
    slope = np.hypot(*np.gradient(h, 900 / (len(h) - 1)))
    lake = (water > h) | (h < 0)
    coast = nd.distance_transform_edt(~lake) * 900 / (len(h) - 1)
    nearest = nd.distance_transform_edt(
        ~lake, return_distances=False, return_indices=True
    )
    level = water[tuple(nearest)]
    wet = (1 - smooth(0.02, 2.4, h - level)) * (1 - smooth(0.8, 6.3, coast))
    tree = np.zeros_like(h)
    from build_sanctuary_pack import SPECIES

    for p in json.loads((src / ISLAND / "props-v2.json").read_text()):
        if p["kind"] in (*SPECIES, "ancient_mother_tree"):
            xx, _, zz = p["position"]
            j, i = np.rint((np.array([xx, zz]) + 450) * (len(h) - 1) / 900).astype(int)
            tree[i, j] += min(3, p["scale"] ** 2)
    understory = np.clip(
        nd.gaussian_filter(tree, 1.25) * 6.8 + nd.gaussian_filter(tree, 4) * 4, 0, 1
    )
    mineral = smooth(-14, -2, m["thermal"])
    path = 1 - smooth(0.1, 2.55, np.minimum(route + 1.2, m["trail"]))
    rock = np.maximum(
        smooth(0.32, 0.76, slope),
        smooth(-71, -105, z) * (1 - smooth(6, 25, m["gorge"])),
    )
    sand = (
        (1 - smooth(3, 31, m["inland"]))
        * smooth(145, 257, z)
        * (1 - smooth(0.27, 0.55, slope))
    )
    return h, {
        "wet": wet,
        "tree": understory,
        "path": path,
        "mineral": mineral,
        "rock": rock,
        "sand": sand,
        "edge": m["thermal"],
    }


def macro(src, h, fields):
    before = np.asarray(
        Image.open(src / ISLAND / "geology/pigment.png").convert("RGB"),
        dtype=np.float32,
    )
    n = len(before)
    axis = (np.arange(n) + 0.5) * 900 / n - 450
    colors = np.empty_like(before, dtype=np.uint8)
    relief = np.empty((n, n), np.float32)
    for j in range(0, n, 96):
        x, z = np.meshgrid(axis, axis[j : j + 96])
        uv = [(z + 450) * (len(h) - 1) / 900, (x + 450) * (len(h) - 1) / 900]

        def at(grid, coordinates=uv):
            return nd.map_coordinates(grid, coordinates, order=1, mode="nearest")

        height = at(h)
        f = {k: at(v) for k, v in fields.items()}
        orig = before[j : j + len(x)]
        greener = smooth(2, 25, orig[:, :, 1] - orig[:, :, 0])
        raw = orig * (1 + greener[..., None] * [-0.18, -0.085, -0.015])
        light = np.sin(0.091 * x + 0.053 * z + 0.44 * np.sin(0.17 * z)) + 0.6 * np.cos(
            0.061 * z - 0.1 * x
        )

        def glaze(color, weight):
            nonlocal raw
            raw = raw + (np.asarray(color) - raw) * np.clip(weight, 0, 1)[..., None]

        glaze([50, 118, 71], greener * (0.20 + 0.09 * light))
        glaze([148, 151, 55], greener * np.maximum(light - 0.28, 0) * 0.22)
        glaze([77, 76, 39], f["tree"] * (0.48 + 0.12 * light))
        glaze([113, 83, 51], f["path"] * 0.68)
        u = x + 0.95 * np.sin(0.15 * z) + 1.2 * np.cos(0.27 * x + 0.045 * z)
        v = z + 1.4 * np.sin(0.19 * x)
        stone = draw(field_tiles()[2], u * 10.5, (v * 0.23 + height * 1.2) * 12)
        thermal = draw(
            field_tiles()[3],
            (u * 0.7 - v * 0.33) * 12,
            (f["edge"] * 0.76 + height * 1.7 + v * 0.12) * 24,
        )
        snow = smooth(110, 135, height) * smooth(145, 216, orig.mean(-1))
        glaze(
            stone * np.array([0.86, 0.99, 1.01]),
            f["rock"] * 0.85 * (1 - snow * 0.96) * (1 - f["mineral"]),
        )
        glaze(thermal * [1.03, 0.98, 0.89], f["mineral"] * 0.94)
        glaze([172, 141, 88], f["sand"] * 0.15)
        dark = raw * [0.58, 0.63, 0.64] + [7, 8, 7]
        glaze(dark, f["wet"] * (1 - f["mineral"] * 0.62))
        colors[j : j + len(x)] = np.uint8(np.rint(np.clip(raw, 0, 255)))
        relief[j : j + len(x)] = (raw @ [0.24, 0.60, 0.16]) * (
            0.0009 + 0.0062 * f["rock"] + 0.0044 * f["mineral"]
        )
    dy, dx = np.gradient(relief - nd.gaussian_filter(relief, 6), 900 / n)
    norm = np.stack((-dx, dy, np.ones_like(dx)), -1)
    norm /= np.linalg.norm(norm, axis=-1, keepdims=True)
    Image.fromarray(colors).save(OUT / "pigment.png")
    Image.fromarray(np.uint8(np.rint(127.5 * (1 + norm)))).save(OUT / "relief.png")
    return colors


def terrain(src):
    h, fields = masks(src)
    colors = macro(src, h, fields)
    means = atlas()
    path = ISLAND / "terrain-chunks.glb"
    g = Finish(src / path)
    g.doc["samplers"][0].update(minFilter=9987, magFilter=9729)
    g.doc["samplers"][1].update(minFilter=9987, magFilter=9729)
    for mesh in g.doc["meshes"]:
        p = mesh["primitives"][0]
        a = p["attributes"]
        pos = g.attr(a["POSITION"])
        uv = g.attr(a["TEXCOORD_0"])
        if "COLOR_0" not in a:
            f = {k: sample_grid(v, pos) for k, v in fields.items() if k != "edge"}
            rough = 0.84 - 0.19 * f["rock"] - 0.13 * f["mineral"] - 0.43 * f["wet"]
            g.set_stream(
                a["TEXCOORD_1"], np.c_[rough, np.full(len(rough), 1022 / 1024)]
            )
            continue
        faces = g.attr(p["indices"]).reshape(-1, 3)
        grid = np.rint((pos[:, [0, 2]] + 450) * (len(h) - 1) / 900).astype(int)
        cell_min = grid[faces].min(axis=1)
        owner = np.empty_like(grid)
        owner[faces.ravel()] = np.repeat(cell_min, 3, axis=0)
        i, j = owner.T
        rand = ((i * 73856093) ^ (j * 19349663)) & 0x7FFFFFFF
        rand = ((rand ^ (rand >> 14)) * 1597334677) & 0x7FFFFFFF
        rand = rand ^ (rand >> 13)
        slot = rand % 4
        for key, start, count, threshold in (
            ("tree", 4, 2, 0.69),
            ("path", 4, 2, 0.55),
            ("rock", 6, 3, 0.37),
            ("sand", 14, 2, 0.40),
            ("wet", 12, 2, 0.4),
            ("mineral", 9, 3, 0.36),
        ):
            hit = fields[key][j, i] > threshold
            slot = np.where(hit, start + rand % count, slot)
        coord = grid - owner
        flip = ((rand[:, None] >> np.array([6, 12])) & 1).astype(bool)
        coord = np.where(flip, 1 - coord, coord)
        swap = ((rand >> 19) & 1).astype(bool)
        coord[swap] = coord[swap, ::-1]
        q = (np.c_[slot % 4, slot // 4] + (4.5 + coord * 247) / 256) / 4
        # Generate contact tangents from the same UV channel as the normal map.
        # Keep the geographic coordinates available on UV1 at near distance.
        g.set_stream(a["TEXCOORD_0"], q)
        g.set_stream(a["TEXCOORD_1"], uv)
        u, v = np.clip((uv * len(colors)).astype(int), 0, len(colors) - 1).T
        g.set_stream(
            a["COLOR_0"], np.minimum(1, linear(colors[v, u] / 255) / means[slot]), True
        )
    contact = g.doc["materials"][1]
    contact["normalTexture"]["texCoord"] = 0
    for field in ("baseColorTexture", "metallicRoughnessTexture"):
        contact["pbrMetallicRoughness"][field]["texCoord"] = 0
    contact["occlusionTexture"] = {"index": 4, "texCoord": 0, "strength": 0.65}
    g.write(ASSETS / path)
    print("Terrain pigment, contact atlas, wet rims and LOD colours baked", flush=True)

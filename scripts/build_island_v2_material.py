"""Paint altitude, drainage and exposed bedrock into the island material."""

import numpy as np
from build_island_v2 import OUT, STEP, footprint, noise, smooth
from PIL import Image
from scipy import ndimage as nd


def drainage(h):
    # D8 accumulation in descending height order, with real sinks in the pools.
    rows, cols = np.indices(h.shape)
    grade = np.zeros_like(h)
    receiver = np.arange(h.size).reshape(h.shape)
    for dz, dx in [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
    ]:
        rz = np.clip(rows + dz, 0, len(h) - 1)
        cx = np.clip(cols + dx, 0, len(h) - 1)
        fall = (h - h[rz, cx]) / np.hypot(dx, dz)
        runs = fall > grade
        receiver[runs] = rz[runs] * len(h) + cx[runs]
        grade = np.maximum(grade, fall)
    volume = np.ones(h.size)
    receiver = receiver.ravel()
    for i in np.argsort(h, axis=None)[::-1]:
        if receiver[i] != i:
            volume[receiver[i]] += volume[i]
    return nd.gaussian_filter(np.log1p(volume.reshape(h.shape)), 0.75)


def paint(gx, gz, h, water, masks):
    from build_island_v2_mesh import paths

    trail, _, _ = paths(h, water)
    out = OUT / "geology"
    out.mkdir(parents=True, exist_ok=True)
    size = 2048
    color = np.empty((size, size, 3), dtype=np.uint8)
    normals = np.empty_like(color)
    dz, dx = np.gradient(h, STEP)
    slope = np.hypot(dx, dz)
    catch = drainage(h)
    study = np.asarray(
        Image.open(OUT / "source/material-study.png").convert("RGB"), dtype=np.float32
    )
    rows, cols = study.shape[:2]
    tiles = []
    for row, col in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        tile = study[
            row * rows // 2 + 4 : (row + 1) * rows // 2 - 4,
            col * cols // 2 + 4 : (col + 1) * cols // 2 - 4,
        ]
        gray = np.log(np.maximum(8, tile @ np.array([0.25, 0.6, 0.15])))
        residual = gray - nd.gaussian_filter(gray, 30)
        tiles.append(np.clip(residual / (0.04 + residual.std()), -2.65, 2.65))

    def lithology(index, u, v, metres):
        tex = tiles[index]
        return nd.map_coordinates(
            tex,
            [v / metres * tex.shape[0], u / metres * tex.shape[1]],
            mode="mirror",
            order=1,
        )

    axis = (np.arange(size) + 0.5) * 900 / size - 450
    for start in range(0, size, 128):
        x, z = np.meshgrid(axis, axis[start : start + 128])
        uv = [(z + 450) / STEP, (x + 450) / STEP]

        def sample(grid, coords=uv):
            return nd.map_coordinates(grid, coords, order=1, mode="nearest")

        height = sample(h)
        g = sample(slope)
        damp = sample(catch)
        n = noise(x, z, 19, 171)
        scrub = noise(x, z, 6, 105)
        small = noise(x, z, 2.6, 32)
        grain = noise(x, z, 0.88, 41)
        fractured = noise(x + 0.62 * z, z * 0.48, 4.1, 52)
        strata = noise(x * 0.6 + z * 0.28, z + height * 2.8, 3.7, 69)
        fleck = 0.42 * scrub + 0.22 * small + 0.13 * grain
        tone = np.zeros((*x.shape, 3)) + [119, 157, 77]

        def brush(rgb, w):
            nonlocal tone
            tone += np.clip(w, 0, 1)[..., None] * (np.asarray(rgb) - tone)

        def zone(cx, cz, rx, rz, east=x + 6 * n, south=z + 5 * scrub):
            return 1 - smooth(0.55, 1.3, footprint(east, south, cx, cz, rx, rz))

        exposure = np.clip(0.5 + 0.65 * sample(dx) - 0.42 * sample(dz), 0, 1)
        brush([77, 132, 78], 0.3 + 0.27 * n + 0.19 * scrub)
        brush(
            [183, 178, 91],
            smooth(0.15, 1.18, 0.32 * scrub + 0.18 * small + 0.82 * n + 0.38 * exposure)
            * 0.65,
        )
        brush([61, 117, 83], smooth(1.8, 4.2, damp) * 0.59)
        woods = zone(-200, 159, 102, 107)
        brush([62, 108, 70], woods * (0.83 + 0.19 * scrub))
        brush([143, 118, 64], woods * smooth(0.01, 0.95, n + fleck) * 0.85)
        brush([125, 168, 69], zone(95, 185, 65, 56) * (0.65 + 0.22 * small))
        brush([175, 172, 84], zone(-240, -10, 116, 82) * (0.35 + 0.38 * scrub))
        brush([95, 108, 68], smooth(42, 91, height) * (0.72 + 0.22 * scrub))
        brush([148, 117, 81], zone(-211, -174, 96, 86) * (0.55 + 0.35 * scrub))
        amber = zone(229, -68, 101, 109)
        brush([194, 146, 77], amber * (0.75 + 0.25 * scrub))
        brush([142, 156, 72], amber * (1 - smooth(0.09, 0.29, g)) * (0.65 + 0.29 * n))
        # Fissured outcrop, colonised ledges, thin scree fans and snow tongues.
        outcrop = smooth(0.29, 0.89, g + 0.19 * scrub + 0.14 * fractured)
        crag = smooth(78, 129, height)
        brush([153, 146, 125], np.maximum(outcrop * 0.90, crag * 0.86))
        brush(
            [98, 97, 95],
            np.maximum(outcrop, crag) * smooth(-0.17, 0.75, fractured + 0.32 * strata),
        )
        brush(
            [184, 173, 147],
            np.maximum(outcrop, crag) * smooth(0.1, 0.78, strata) * 0.70,
        )
        brush(
            [235, 241, 234],
            smooth(109, 129, height + 8 * n + 6 * strata)
            * (1 - smooth(0.39, 1.48, g + 0.18 * scrub))
            * (0.91 + 0.10 * small),
        )
        gorge = (1 - smooth(9, 32, sample(masks["gorge"]))) * smooth(-74, -110, z)
        brush([73, 84, 76], gorge * (0.74 + 0.25 * strata))
        brush([163, 174, 103], gorge * smooth(0.14, 0.83, scrub) * 0.55)
        mineral = sample(masks["thermal"])
        thermal = smooth(-11, -1, mineral + 1.1 * small)
        brush(
            [112, 102, 88],
            smooth(-14, -7, mineral)
            * (1 - smooth(-5, -2, mineral))
            * (0.65 + 0.27 * strata),
        )
        brush([230, 211, 163], thermal * (0.93 + 0.10 * strata))
        brush([193, 165, 113], thermal * smooth(0.2, 0.85, fractured) * 0.47)
        marsh = zone(274, 77, 43, 53)
        brush([105, 130, 79], marsh)
        brush([103, 96, 71], marsh * smooth(1.4, 3.0, damp) * 0.68)
        inland = sample(masks["inland"])
        beach = (1 - smooth(6, 39, inland + 4.5 * scrub)) * smooth(145, 258, z)
        brush([226, 202, 146], beach)
        brush([183, 164, 116], beach * (1 - smooth(0.1, 2.1, height)) * 0.83)
        rocky_shore = smooth(0.20, 0.70, g + 0.09 * fractured) * (
            1 - smooth(8, 22, inland)
        )
        brush([103, 103, 92], rocky_shore)
        cove = zone(-190, 279, 52, 31)
        brush([92, 96, 88], cove * (0.82 + 0.16 * strata))
        wet = sample(water) - height
        # Vegetation follows the bank to the waterline. Exposed shingle
        # occupies point bars and the ford, not a distance band around all water.
        gravel = (
            zone(14, 218, 22, 9) * 0.82
            + zone(-27, 258, 14, 8) * 0.72
            + zone(23, 20, 12, 9) * 0.69
        )
        riverside = 1 - smooth(9, 26, sample(masks["river"]))
        lakeside = 1 - smooth(0, 9, abs(sample(masks["lake_edge"])))
        brush([72, 133, 74], np.maximum(riverside, lakeside) * (0.63 + 0.25 * n))
        brush([126, 128, 104], np.clip(gravel, 0, 1) * (0.80 + 0.18 * small))
        brush([85, 105, 93], lakeside * smooth(0.27, 0.70, g + 0.16 * small) * 0.84)
        brush([75, 111, 101], smooth(0.05, 1.5, wet) * 0.58 * (1 - thermal))
        brush(
            [102, 125, 67],
            (1 - smooth(4, 15, sample(masks["marsh"]))) * (0.65 + 0.23 * scrub),
        )
        worn = np.minimum(sample(trail) + 1.3, sample(masks["trail"]))
        brush([168, 146, 99], (1 - smooth(0.55, 2.4, worn + 0.54 * small)) * 0.54)
        # Distribute scanned-scale structure by catchment and slope. Sampling
        # inclined coordinates keeps the fractures from stretching up cliffs.
        u = x + 2.4 * n + 0.9 * scrub
        v = z + 1.7 * scrub
        turf = lithology(0, u, v, 21)
        stone = lithology(1, u + 0.43 * height, v + 1.04 * height, 33)
        shingle = lithology(2, u, v, 15)
        sand = lithology(3, u, v, 26)
        rock = np.maximum.reduce([outcrop, crag, rocky_shore, gorge * 0.85])
        sediment = np.maximum(np.clip(gravel, 0, 1), cove * 0.8)
        detail = turf * (1 - rock) + stone * rock
        detail = detail * (1 - beach) + sand * beach
        detail = detail * (1 - sediment) + shingle * sediment
        tone *= np.exp(detail * (0.105 + 0.13 * rock))[..., None]
        tone += (4 * n + 3 * scrub + 3 * small + 2 * grain + 3 * strata * outcrop)[
            ..., None
        ]
        color[start : start + len(x)] = np.uint8(np.clip(tone, 0, 255))
        # Residual surface normal in UV tangent space. The mesh already
        # supplies the slope normal, so it must not be baked a second time.
        micro = (
            0.047 * small
            + 0.032 * grain
            + 0.095 * fractured * (0.15 + outcrop)
            + detail * (0.017 + 0.068 * rock)
        )
        gy, gx_ = np.gradient(micro, 900 / size)
        normal = np.stack((-gx_, gy, np.ones_like(gy)), axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        normals[start : start + len(x)] = np.uint8(np.rint(127.5 * (1 + normal)))
    Image.fromarray(color).save(out / "pigment.png")
    Image.fromarray(normals).save(out / "relief.png")
    # Contact atlas. Remove low-frequency illumination from each swatch,
    # preserving its actual grains, joints and blades under the local pigment.
    atlases = [Image.new("RGB", (1024, 1024)) for _ in range(3)]
    for index in range(4):
        r, c = divmod(index, 2)
        tile = study[
            r * rows // 2 + 4 : (r + 1) * rows // 2 - 4,
            c * cols // 2 + 4 : (c + 1) * cols // 2 - 4,
        ]
        tile = np.asarray(
            Image.fromarray(tile.astype("uint8")).resize(
                (512, 512), Image.Resampling.LANCZOS
            ),
            float,
        )
        if index == 0:
            tile = np.asarray(
                Image.open(OUT / "source/meadow-floor.png")
                .convert("RGB")
                .resize((512, 512), Image.Resampling.LANCZOS),
                float,
            )
        lum = tile @ np.array([0.25, 0.6, 0.15])
        local = np.clip(
            np.log((lum + 18) / (nd.gaussian_filter(lum, 24) + 18)), -1.4, 1.05
        )
        chroma = tile - lum[..., None]
        contrast = 0.28 if index == 0 else 0.43
        dye = 208 * np.exp(contrast * local[..., None]) + 0.46 * (
            chroma - chroma.mean(axis=(0, 1))
        )
        # Broad soft leaf volumes; thin high-contrast blades do not emboss
        # every vein into the metre-scale lighting normal.
        dy, dx = np.gradient(nd.gaussian_filter(local, 3 if index == 0 else 1.3))
        normal = np.stack(
            (-dx, dy, np.ones_like(dy) * (2.6 if index == 0 else 1.6)), axis=-1
        )
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        orm = np.stack(
            (
                240 + 14 * local,
                (211 if index != 2 else 176) + 16 * local,
                np.zeros_like(dy),
            ),
            axis=-1,
        )
        for atlas, layer in zip(atlases, [dye, 127.5 * (normal + 1), orm]):
            atlas.paste(
                Image.fromarray(np.uint8(np.clip(layer, 0, 255))), (c * 512, r * 512)
            )
    for atlas, name in zip(
        atlases, ["close-pigment", "close-normal", "close-roughness"]
    ):
        atlas.save(out / (name + ".png"))
    return color

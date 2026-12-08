"""Bake the coat sheets in glTF UV space. Flow RG is signed unit (dU,dV)."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

HERE = (
    Path(__file__).resolve().parents[1]
    / "crates/alife_game_app/assets/creatures/hearthling"
)
GROOM = HERE / "groom"
SIZE = 2048
CHART = {
    "head": (0, 0, 1024, 752),
    "body": (0, 752, 1024, 1504),
    "tail": (1024, 0, 2048, 600),
    "ear": (1024, 600, 1536, 1148),
    "earback": (1536, 600, 2048, 1148),
    "arm": (0, 1504, 512, 2048),
    "leg": (512, 1504, 1024, 2048),
    "nose": (1024, 1300, 1336, 1600),
    "eye": (1336, 1300, 2048, 2012),
    "brow": (1024, 1600, 1336, 1824),
    "lid": (1024, 1824, 1336, 2048),
}
PAD = 0.045


def uv_for(key, uv):
    x, y, r, b = CHART[key]
    if key in ("head", "body"):
        uv = np.array(uv, copy=True)
        uv[..., 1] = (
            uv[..., 1] * 0.76 if key == "head" else 0.64 + uv[..., 1] * 1.02
        ) / 1.67
        x, y, r, b = 0, 0, 1024, 1504
    return (np.clip(uv, -0.044, 1.044) * (1 - 2 * PAD) + PAD) * [
        (r - x) / SIZE,
        (b - y) / SIZE,
    ] + [x / SIZE, y / SIZE]


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * np.asarray(t)[..., None]


def paint():
    GROOM.mkdir(exist_ok=True)
    source = (
        np.asarray(Image.open(GROOM / "fox-pelt-study.jpg").convert("L"), float) / 255
    )
    log = np.log(source + 0.12)
    signal = (
        log
        - nd.gaussian_filter(log, 22)
        + 0.26 * (nd.gaussian_filter(log, 22) - log.mean())
    )
    normal = np.full((SIZE, SIZE, 3), [128, 128, 255], np.uint8)
    flow = np.full_like(normal, [128, 255, 0])
    albedo = np.full_like(normal, [145, 83, 46])
    elder = albedo.copy()
    orm = np.full_like(normal, [255, 220, 0])
    sss = np.zeros((SIZE, SIZE), np.uint8)

    def sample(x, y):
        return nd.map_coordinates(
            signal, [y * len(source), x * len(source)], order=1, mode="mirror"
        )

    for key, (x, y, r, b) in CHART.items():
        Y, X = np.indices((b - y, r - x))
        u = ((X + 0.5) / (r - x) - PAD) / (1 - 2 * PAD)
        v = ((Y + 0.5) / (b - y) - PAD) / (1 - 2 * PAD)
        ang = (u - 0.5) * 2 * np.pi
        red = np.array([171.0, 88, 43])
        cream = np.array([239.0, 218, 182])
        dark = np.array([83.0, 53, 40])
        col = np.broadcast_to(red, (*u.shape, 3)).copy()
        frost = np.zeros_like(u)
        thickness = np.zeros_like(u)
        drift = np.zeros_like(u)
        tilt = np.zeros_like(u)
        coverage = np.ones_like(u)
        freq = (1.58, 1.22)
        gain = 0.88
        rough = 0.86
        if key == "head":
            # Hair parts along the bridge of the nose and fans over both cheeks.
            side = np.sin(ang)
            drift = 0.16 * side * np.sin(np.pi * (v - 0.10)) + 0.038 * np.sin(
                ang * 2 + v * 4
            )
            tilt = 0.16 * side * np.pi * np.cos(np.pi * (v - 0.10)) + 0.152 * np.cos(
                ang * 2 + v * 4
            )
            # Cream cheek fans curve around a darker teardrop on each side
            # of the short muzzle. Fur-grain breaks the limits of each marking.
            phi = np.abs(ang)
            tuft = sample((u - drift) * 2.15 + 0.4, v * 1.80 + 0.23)
            stroke = 0.022 * np.tanh(4 * tuft)
            base = np.broadcast_to([169.0, 79.0, 46.0], (*u.shape, 3)).copy()
            base = mix(base, [142, 66, 44], smooth(1.03, 2.40, phi) * 0.60)
            cheek_r = ((phi - 1.035) / 0.52) ** 2 + (
                (v - 0.646 + 0.074 * (phi - 1.035)) / 0.165
            ) ** 2
            cheek = 1 - smooth(0.64, 1.18, cheek_r + 3.2 * stroke)
            muzzle_r = (phi / 0.565) ** 2 + ((v - 0.710) / 0.171) ** 2
            muzzle = 1 - smooth(0.54, 1.20, muzzle_r + 3 * stroke)
            cheek *= 1 - smooth(1.43, 1.84, phi)
            col = mix(base, [235, 212, 177], cheek * 0.96)
            col = mix(col, [246, 222, 186], muzzle)
            trail = (
                np.exp(-(((phi - (0.328 + 0.92 * (v - 0.52))) / 0.087) ** 2))
                * smooth(0.48, 0.60, v)
                * (1 - smooth(0.74, 0.88, v))
            )
            col = mix(col, [117, 54, 35], trail * 0.46)
            ex = (phi - 0.582) / 0.285
            ey = (v - 0.510) / 0.105
            col = mix(col, [88, 49, 36], 0.64 * np.exp(-1.25 * (ex * ex + ey * ey)))
            brow_r = ((phi - 0.605 - 0.46 * (v - 0.336)) / 0.164) ** 2 + (
                (v - 0.336 - 0.094 * (phi - 0.605)) / 0.065
            ) ** 2
            brow = 1 - smooth(0.30, 1.30, brow_r + 7.2 * stroke)
            col = mix(col, [243, 222, 186], brow * 0.95)
            frost = np.clip(
                0.65 * muzzle
                + 0.45 * cheek
                + 0.75 * brow
                + 0.10 * np.exp(-((ang / 0.55) ** 2) - ((v - 0.27) / 0.28) ** 2),
                0,
                1,
            )
        elif key == "body":
            bib = (1 - smooth(0.19, 0.72, np.abs(ang) / np.pi)) * smooth(1.02, 0.73, v)
            bib *= 1 - smooth(0.76, 1.06, v + 0.30 * np.abs(np.sin(ang)))
            col = mix(col, cream, bib)
            col = mix(
                col, [138, 69, 39], 0.46 * smooth(0.27, 0.85, np.abs(ang) / np.pi)
            )
            drift = 0.055 * np.sin(ang) * np.sin(v * 4)
            tilt = 0.22 * np.sin(ang) * np.cos(v * 4)
            frost = 0.16 * bib
            freq = (2.1, 1.6)
        elif key == "tail":
            wave = (
                v + 0.016 * np.cos(ang * 2 + v * 11) + 0.009 * np.sin(ang * 3 - v * 7)
            )
            band = sum(
                np.exp(-(((wave - c) / w) ** 4))
                for c, w in (
                    (0.196, 0.036),
                    (0.361, 0.043),
                    (0.545, 0.049),
                    (0.731, 0.050),
                )
            )
            edge = sample(u * 2.35, v * 2.10)
            band = np.clip(band * (0.89 + 0.09 * np.tanh(4 * edge)), 0, 1)
            col = mix([153.0, 71.0, 44.0], [216.0, 165.0, 112.0], band)
            tip = smooth(0.815, 0.910, wave + 0.014 * np.tanh(4 * edge))
            col = mix(col, [237.0, 205.0, 163.0], tip)
            frost = 0.24 * tip + 0.13 * band
            drift = 0.058 * np.sin(ang + v * 6) + 0.027 * np.sin(2 * ang - v * 4)
            tilt = 0.35 * np.cos(ang + v * 6) - 0.108 * np.cos(2 * ang - v * 4)
            freq = (1.5, 1.9)
        elif key in ("ear", "earback"):
            rad = np.sqrt(((u - 0.5) * 2) ** 2 + ((v - 0.5) * 2) ** 2)
            top = smooth(0.43, 0.08, v) * smooth(0.17, 0.65, u)
            if key == "ear":
                col = mix([187, 122, 105], [224, 169, 145], smooth(0.22, 0.85, rad))
                col = mix(col, [249, 230, 198], smooth(0.57, 0.80, rad))
                base = smooth(0.70, 0.15, u) * smooth(0.43, 0.87, v)
                col = mix(col, cream, base * 0.94)
                thickness = (1 - smooth(0.35, 0.95, rad)) * 0.45 + 0.08 * (
                    1 - smooth(0.84, 1, rad)
                )
                gain = 0.27
                coverage = 0.15 + 0.50 * smooth(0.40, 0.87, rad)
                rough = 0.78
            if key == "earback":
                col = mix(col, [119, 63, 41], 0.42 * top)
                col = mix(col, [239, 215, 183], smooth(0.73, 0.96, rad))
            frost = 0.9 * top + 0.12 * smooth(0.4, 0.85, rad)
            drift = 0.32 * (1 - v) ** 2
            tilt = -0.64 * (1 - v)
            freq = (1, 1.16)
        elif key in ("arm", "leg"):
            foot = smooth(0.50, 0.86, v)
            col = mix(col, dark if key == "arm" else cream, foot)
            drift = 0.05 * np.sin(ang + v * 3)
            tilt = 0.15 * np.cos(ang + v * 3)
            freq = (1.3, 1.45)
        elif key == "brow":
            col[:] = [94, 56, 36]
            freq = (1.1, 0.6)
        elif key == "lid":
            col[:] = [147, 85, 50]
            freq = (1.2, 0.65)
        elif key == "nose":
            col[:] = [83, 51, 44]
            rough = 0.30
            gain = 0.12
            coverage *= 0
        elif key == "eye":
            xx = (u - 0.5) * 2
            yy = (v - 0.5) * 2
            radius = np.hypot(xx, yy)
            iris = np.asarray(
                Image.open(GROOM / "iris-study.jpg").convert("RGB"), float
            )
            warp = np.interp(
                radius, [0, 0.39, 0.69, 2], [0, 0.280, 0.69, 2]
            ) / np.maximum(0.0001, radius)
            xx = (u - 0.5) * warp / 0.72 + 0.5
            yy = (v - 0.5) * warp / 0.72 + 0.5
            col = np.stack(
                [
                    nd.map_coordinates(
                        iris[:, :, k],
                        [yy * (len(iris) - 1), xx * (len(iris) - 1)],
                        order=1,
                        mode="nearest",
                    )
                    for k in range(3)
                ],
                -1,
            )
            fibers = col @ [0.27, 0.58, 0.15]
            amber = np.stack(
                (13 + 1.52 * fibers, 8 + 0.91 * fibers, 4 + 0.43 * fibers), -1
            )
            amber *= (0.76 + 0.24 * smooth(0.18, 0.78, v))[..., None]
            amber = mix(amber, [54, 31, 23], smooth(0.51, 0.68, radius))
            col = mix([14.0, 10.0, 9.0], amber, smooth(0.330, 0.385, radius))
            col = mix(col, [149, 116, 91], smooth(0.72, 0.92, radius))
            rough = 0.24
            gain = 0
            coverage *= 0
        if key in ("body", "arm", "leg"):
            col[:] = [244.0, 239.0, 229.0]
        grain = sample((u - drift) * freq[0] + 0.23, v * freq[1] + 0.17)
        guard = sample(
            (u - drift * 0.83) * freq[0] * 1.81 + 0.7, v * freq[1] * 1.65 + 0.41
        )
        hair = 0.72 * grain + 0.28 * guard
        if key == "arm":
            # Individual lighter arm hairs carry into the darker paw along
            # the length of the hair rather than tracing a transverse cuff.
            transition = np.exp(-(((v - 0.57) / 0.24) ** 2))
            flecks = np.tanh(4.2 * grain)
            col *= (1 - 0.11 * transition * (1 - flecks))[..., None]
        relief = hair * coverage
        if key == "nose":
            rand = np.random.default_rng(724)
            hits = rand.uniform(size=u.shape) > 0.967
            dist = nd.distance_transform_edt(~hits)
            relief = np.sin(np.minimum(dist / 4.8, 1) * np.pi / 2) * 0.28
            hair = relief - 0.18
        # Direction measured in normalized atlas texture space, +V is glTF down.
        vx = tilt * (r - x) / (b - y)
        vy = np.ones_like(vx)
        if key == "head":
            crown_flow = (1 - smooth(0.10, 0.35, v)) * (
                1 - smooth(0.7, 1.0, np.abs(ang) / np.pi)
            )
            vx = vx * (1 - crown_flow) + np.sin(ang + 0.24) * crown_flow
            vy = vy * (1 - crown_flow) - np.cos(ang + 0.24) * crown_flow
        l = np.maximum(1e-8, np.sqrt(vx * vx + vy * vy))
        region = np.s_[y:b, x:r]
        flow[region] = np.uint8(
            np.clip(
                np.stack((0.5 + 0.5 * vx / l, 0.5 + 0.5 * vy / l, coverage), -1) * 255
                + 0.5,
                0,
                255,
            )
        )
        col *= np.exp(gain * hair[..., None])
        col = np.clip(col, 0, 255)
        frosting = np.clip(frost * (0.55 + 0.45 * smooth(-0.14, 0.25, guard)), 0, 0.94)
        silver = np.array([226, 222, 209]) * np.exp(0.40 * hair[..., None])
        albedo[region] = col.astype("u1")
        elder[region] = np.clip(mix(col, silver, frosting), 0, 255).astype("u1")
        dy, dx = np.gradient(nd.gaussian_filter(relief, 0.62))
        n = np.stack((-dx * 1.45, dy * 1.45, np.ones_like(u)), -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        normal[region] = np.rint((n + 1) * 127.5).astype("u1")
        occlusion = np.clip(0.96 + 0.19 * relief - 0.12 * thickness, 0.73, 1)
        orm[region] = np.uint8(
            np.clip(
                np.stack((occlusion, rough + 0.09 * relief, 0 * u), -1) * 255, 0, 255
            )
        )
        sss[region] = np.uint8(np.clip(thickness, 0, 1) * 255)
    for name, im in (
        ("albedo", albedo),
        ("elder-albedo", elder),
        ("fur-normal", normal),
        ("roughness-ao", orm),
        ("fur-flow", flow),
        ("ear-sss", sss),
    ):
        join_coat_chart(im, name)
        Image.fromarray(im).save(GROOM / (name + ".png"))
    locks()


def join_coat_chart(atlas, name):
    """Use one continuous longitude/height chart through the sculpted throat."""
    yy, xx = np.indices((1504, 1024))
    u = ((xx + 0.5) / 1024 - PAD) / (1 - 2 * PAD)
    height = 2.01 - 1.67 * ((yy + 0.5) / 1504 - PAD) / (1 - 2 * PAD)
    layers = []
    for key, v in (("head", (2.01 - height) / 0.76), ("body", (1.37 - height) / 1.02)):
        x, y, r, b = CHART[key]
        local = atlas[y:b, x:r]
        cols = np.clip((u * (1 - 2 * PAD) + PAD) * (r - x) - 0.5, 0, r - x - 1)
        rows = np.clip((v * (1 - 2 * PAD) + PAD) * (b - y) - 0.5, 0, b - y - 1)
        channels = local[:, :, None] if local.ndim == 2 else local
        layers.append(
            np.stack(
                [
                    nd.map_coordinates(
                        channels[:, :, i].astype("f"), [rows, cols], order=1
                    )
                    for i in range(channels.shape[2])
                ],
                -1,
            )
        )
    blend = smooth(1.17, 1.39, height)[..., None]
    if name in ("albedo", "elder-albedo"):
        # Bake the breast marking once across the continuous chart. Baking
        # pigment and then blending vertex colors again would bleach the nape.
        angle = (u - 0.5) * 2 * np.pi
        rx = np.interp(
            height,
            [0.38, 0.57, 0.76, 0.94, 1.22, 1.38],
            [0.23, 0.34, 0.34, 0.32, 0.25, 0.35],
        )
        rz = np.interp(
            height,
            [0.38, 0.57, 0.76, 0.94, 1.22, 1.38],
            [0.18, 0.26, 0.26, 0.23, 0.18, 0.25],
        )
        z = 0.012 + rz * np.cos(angle)
        bib = np.exp(
            -((rx * np.sin(angle) / 0.275) ** 2) - ((height - 0.745) / 0.41) ** 2
        ) * smooth(-0.06, 0.13, z)
        pigment = mix([157.0, 76.0, 43.0], [202.0, 138.0, 83.0], bib)
        if name == "elder-albedo":
            pigment = mix(
                pigment, [207.0, 193.0, 170.0], 0.12 * bib * smooth(0.7, 1.28, height)
            )
        layers[1] *= (pigment / [244.0, 239.0, 229.0]) ** smooth(0.94, 1.105, height)[
            ..., None
        ]
    pixels = layers[0] * blend + layers[1] * (1 - blend)
    if name == "fur-normal":
        n = pixels / 127.5 - 1
        pixels = (
            n / np.maximum(1.0e-6, np.linalg.norm(n, axis=2, keepdims=True)) + 1
        ) * 127.5
    if name == "fur-flow":
        rg = pixels[:, :, :2] / 127.5 - 1
        pixels[:, :, :2] = (
            rg / np.maximum(1.0e-6, np.linalg.norm(rg, axis=2, keepdims=True)) + 1
        ) * 127.5
    atlas[:1504, :1024] = (
        np.rint(pixels if atlas.ndim == 3 else pixels[:, :, 0])
        .clip(0, 255)
        .astype("u1")
    )


def locks():
    # Each tile contains an actual tapered fan of individual, slightly parted
    # hairs. The alpha mip chain can resolve a whole lock or its outer strands.
    rng = np.random.default_rng(224)
    n = 512
    s = 3
    rgba = Image.new("RGBA", (n * s, n * s), (240, 232, 215, 0))
    draw = ImageDraw.Draw(rgba)
    for i in range(4):
        origin = np.array([i % 2, i // 2]) * 256
        for _ in range(84):
            root = rng.normal(0, 0.18)
            tip = root * 0.79 + rng.normal(0, 0.14)
            length = np.clip(
                rng.normal(0.69 + 0.18 * (1 - abs(root) * 2), 0.12), 0.33, 0.96
            )
            emergence = rng.uniform(0.025, 0.20)
            phase = rng.normal(0, 0.045)
            t = np.linspace(0, 1, 15)
            u = (
                0.49
                + root * (1 - t)
                + tip * t
                + phase * np.sin(t * np.pi)
                + 0.024 * np.sin(4 * t + i)
            )
            v = 0.971 - length * t
            line = (np.stack((u.clip(0.025, 0.975), v), -1) * 255 + origin) * s
            for j in range(len(t) - 1):
                draw.line(
                    [tuple(line[j]), tuple(line[j + 1])],
                    fill=(
                        255,
                        255,
                        255,
                        int(225 * smooth(0, emergence, t[j]) * (1 - 0.55 * t[j] ** 2)),
                    ),
                    width=max(1, round((1.10 - 0.94 * t[j]) * s)),
                )
    rgba.resize((n, n), Image.Resampling.LANCZOS).save(GROOM / "guard-hairs.png")


if __name__ == "__main__":
    paint()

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
    "body": (1024, 0, 2048, 752),
    "tail": (0, 752, 1024, 1352),
    "ear": (1024, 752, 1536, 1300),
    "earback": (1536, 752, 2048, 1300),
    "arm": (0, 1352, 512, 2048),
    "leg": (512, 1352, 1024, 2048),
    "nose": (1024, 1300, 1336, 1600),
    "eye": (1336, 1300, 2048, 2012),
    "brow": (1024, 1600, 1336, 1824),
    "lid": (1024, 1824, 1336, 2048),
}
PAD = 0.045


def uv_for(key, uv):
    x, y, r, b = CHART[key]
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
            front = (1 + np.cos(ang)) * 0.5
            drift = 0.16 * side * np.sin(np.pi * (v - 0.10)) + 0.038 * np.sin(
                ang * 2 + v * 4
            )
            tilt = 0.16 * side * np.pi * np.cos(np.pi * (v - 0.10)) + 0.152 * np.cos(
                ang * 2 + v * 4
            )
            face = 1 - smooth(0.15, 0.93, np.abs(ang) / np.pi)
            muzzle = (
                smooth(
                    0.57,
                    0.68,
                    v + 0.17 * np.abs(side) * front - 0.045 * np.cos(ang * 3),
                )
                * face
            )
            col = mix(col, cream, muzzle)
            mantle = smooth(0.18, 0.85, np.abs(ang) / np.pi) * (
                0.25 + 0.52 * smooth(0.6, 0.15, v)
            )
            col = mix(col, [139, 68, 42], mantle)
            ex = (np.abs(ang) - 0.52) / 0.30
            ey = (v - 0.485) / 0.118
            eye = np.exp(-1.55 * (ex * ex + ey * ey))
            col = mix(col, [113, 62, 41], eye * 0.61)
            brow = np.exp(
                -(((np.abs(ang) - 0.54) / 0.25) ** 2) - ((v - 0.32) / 0.055) ** 2
            )
            col = mix(col, [228, 174, 115], brow * 0.72)
            blaze = np.exp(-((ang / 0.17) ** 2) - ((v - 0.35) / 0.32) ** 2)
            col = mix(col, [216, 150, 87], blaze * 0.43)
            # A fine auburn brow runs along the outer orbital ridge.
            arch = np.exp(
                -(((np.abs(ang) - 0.60) / 0.24) ** 4)
                - ((v - (0.323 + 0.039 * ((np.abs(ang) - 0.53) / 0.27) ** 2)) / 0.019)
                ** 2
            )
            col = mix(col, [117, 69, 42], arch * 0.64)
            frost = (
                0.74
                * np.exp(
                    -(((np.abs(ang) - 0.5) / 0.36) ** 2) - ((v - 0.32) / 0.105) ** 2
                )
                + 0.75 * muzzle
                + 0.24 * blaze
            ).clip(0, 1)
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
            markings = 0.18 * np.exp(-(((v - 0.27) / 0.080) ** 2)) + 0.32 * np.exp(
                -(((v - 0.56) / 0.072) ** 2)
            )
            col = mix(col, [107, 57, 36], markings)
            tip = smooth(0.65, 0.76, v + 0.024 * np.cos(ang * 3))
            col = mix(col, cream, tip)
            frost = 0.35 * tip
            drift = 0.058 * np.sin(ang + v * 6) + 0.027 * np.sin(2 * ang - v * 4)
            tilt = 0.35 * np.cos(ang + v * 6) - 0.108 * np.cos(2 * ang - v * 4)
            freq = (1.5, 1.9)
        elif key in ("ear", "earback"):
            rad = np.sqrt(((u - 0.5) * 2) ** 2 + ((v - 0.5) * 2) ** 2)
            top = smooth(0.43, 0.08, v) * smooth(0.17, 0.65, u)
            if key == "ear":
                col = mix([181, 109, 90], [217, 150, 124], smooth(0.22, 0.85, rad))
                col = mix(col, [214, 163, 110], smooth(0.78, 0.97, rad))
                base = smooth(0.70, 0.15, u) * smooth(0.43, 0.87, v)
                col = mix(col, cream, base * 0.94)
                thickness = (1 - smooth(0.35, 0.95, rad)) * 0.85 + 0.12 * (
                    1 - smooth(0.84, 1, rad)
                )
                coverage = 0.38 + 0.62 * smooth(0.40, 0.87, rad)
                rough = 0.78
            col = mix(col, [76, 52, 44], 0.83 * top)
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
            col *= np.array([0.72, 1.02, 0.84])
            col *= (0.72 + 0.28 * smooth(0.2, 0.75, v))[..., None]
            col = mix(col, [226, 209, 183], smooth(0.695, 0.728, radius))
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
        l = np.sqrt(vx * vx + vy * vy)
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
        Image.fromarray(im).save(GROOM / (name + ".png"))
    locks()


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
        for _ in range(135):
            root = rng.normal(0, 0.18)
            tip = root * 0.79 + rng.normal(0, 0.14)
            length = np.clip(
                rng.normal(0.69 + 0.18 * (1 - abs(root) * 2), 0.12), 0.33, 0.96
            )
            shade = int(rng.integers(169, 255))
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
                    fill=(shade, shade, shade, int(230 - 39 * t[j])),
                    width=max(1, round((1.30 - 1.13 * t[j]) * s)),
                )
    rgba.resize((n, n), Image.Resampling.LANCZOS).save(GROOM / "guard-hairs.png")


if __name__ == "__main__":
    paint()

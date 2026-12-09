"""Place the island catalog in biome colonies against the locked HLAND001 field."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from build_island_prop_catalog import CARE, FOOD, GARDEN, TOYS
from build_island_v2 import FIELD, OUT, STEP, sculpt
from build_island_v2_mesh import paths
from build_sanctuary_pack import SPECIES

# Counts, dispersal lengths and species palettes for canopy and understory guilds.
BIOMES = [
    (
        "nursery",
        (95, 185),
        (30, 29),
        5,
        35,
        "hearth_oak lantern_pear_tree",
        "wildflower_patch sunberry_bush",
    ),
    (
        "orchard",
        (110, 80),
        (47, 34),
        42,
        85,
        "lantern_pear_tree lantern_pear_tree golden_peach_tree hearth_oak",
        "wildflower_patch honey_melon_vine sweet_root_tuft",
    ),
    (
        "south_bay",
        (95, 306),
        (100, 30),
        37,
        78,
        "coastal_cypress coastal_cypress hearth_oak",
        "coastal_shrub meadow_seed_grass",
    ),
    (
        "emerald_lake",
        (1, -43),
        (60, 46),
        54,
        93,
        "river_willow silver_birch hearth_oak",
        "marsh_reeds woodland_fern wildflower_patch",
    ),
    (
        "tidepool_cove",
        (-180, 275),
        (66, 35),
        23,
        73,
        "coastal_cypress",
        "coastal_shrub salve_moss_cushion",
    ),
    (
        "whispering_woods",
        (-205, 168),
        (70, 64),
        150,
        185,
        "hearth_oak hearth_oak autumn_maple silver_birch",
        "woodland_fern woodland_fern sunberry_bush sweet_root_tuft",
    ),
    (
        "bramble_ravine",
        (-140, 90),
        (44, 33),
        57,
        95,
        "silver_birch autumn_maple hearth_oak",
        "woodland_fern salve_moss_cushion",
    ),
    (
        "sunlit_meadow",
        (-239, -10),
        (70, 58),
        63,
        125,
        "hearth_oak autumn_maple silver_birch",
        "meadow_seed_grass honey_melon_vine wildflower_patch",
    ),
    (
        "east_marsh",
        (268, 75),
        (45, 54),
        43,
        150,
        "river_willow river_willow silver_birch",
        "marsh_reeds lotus_pad_bloom marsh_reeds salve_moss_cushion",
    ),
    (
        "mist_gorge",
        (-4, -134),
        (39, 52),
        51,
        77,
        "silver_birch highland_pine",
        "woodland_fern salve_moss_cushion",
    ),
    (
        "amber_terraces",
        (227, -65),
        (60, 43),
        101,
        115,
        "sun_fig_tree golden_peach_tree sun_fig_tree",
        "sunberry_bush wildflower_patch meadow_seed_grass",
    ),
    (
        "pine_highlands",
        (-196, -176),
        (85, 70),
        203,
        121,
        "highland_pine highland_pine silver_birch",
        "sweet_root_tuft woodland_fern coastal_shrub",
    ),
    (
        "ember_basin",
        (128, -205),
        (41, 32),
        30,
        96,
        "highland_pine",
        "salve_moss_cushion coastal_shrub",
    ),
    (
        "eagle_crest",
        (18, -312),
        (79, 49),
        42,
        73,
        "highland_pine coastal_cypress",
        "coastal_shrub salve_moss_cushion",
    ),
]


def sample(field, x, z):
    c, r = (x + 450) / STEP, (z + 450) / STEP
    i, j = int(c), int(r)
    u, v = c - i, r - j
    a, b, d, e = field[j, i], field[j, i + 1], field[j + 1, i], field[j + 1, i + 1]
    return float(
        a + (b - a) * u + (e - b) * v if u >= v else a + (e - d) * u + (d - a) * v
    )


def grid(cache=None):
    if cache:
        with np.load(cache) as f:
            cached = {k: f[k] for k in f.files}
            assert cached["h"].astype("<f4").tobytes() == FIELD.read_bytes()[32:]
            return cached
    _, _, h, w, m = sculpt()
    h = h.astype("<f4")
    assert h.tobytes() == FIELD.read_bytes()[32:]
    route, _, _ = paths(h, w)
    return dict(h=h, water=w, route=route, **m)


def build(g):
    h = g["h"]
    water = g["water"]
    rng = np.random.default_rng(43159)
    rows = []
    obstacles = defaultdict(list)

    # Radius is for the physical trunk, rock or toy, not the soft canopy.
    def radius(name):
        if name in SPECIES:
            return 1.25
        return {
            "ancient_mother_tree": 5.8,
            "hearth_pavilion": 4.8,
            "lineage_shrine": 2.1,
            "wooden_bridge": 0,
            "stepping_stones": 0,
            "bramble_thicket": 1.65,
            "volcanic_emberstone": 1.5,
            "mossy_boulder_a": 1.44,
            "mossy_boulder_b": 1.43,
            "garden_bed_wood": 1.25,
            "rope_swing": 1.6,
            "wind_chime_arch": 1.25,
            "celestial_sundial_ring": 0.95,
            "sunberry_bush": 0.65,
            "coastal_shrub": 0.62,
            "trail_cairn": 0.69,
        }.get(name, 0.34)

    def neighbors(x, z):
        for k in range(int(x // 12) - 2, int(x // 12) + 3):
            for j in range(int(z // 12) - 2, int(z // 12) + 3):
                yield from obstacles[k, j]

    def add(
        name,
        x,
        z,
        zone,
        scale=1,
        yaw=0,
        support="land",
        reserved=False,
        inside=False,
        seat=0,
    ):
        if max(abs(x), abs(z)) > 438:
            return False
        x, z = round(x, 3), round(z, 3)
        gh = sample(h, x, z)
        wh = sample(water, x, z)
        dep = wh - gh
        if support == "water" and (
            dep < 0.045 or name == "lotus_pad_bloom" and dep > 2.5
        ):
            return False
        if support == "land" and (dep > 0.012 or gh < 0.15):
            return False
        if support == "reed" and (dep > 0.38 or dep < -0.90 or gh < -1):
            return False
        dx = (sample(h, x + 0.22, z) - sample(h, x - 0.22, z)) / 0.44
        dz = (sample(h, x, z + 0.22) - sample(h, x, z - 0.22)) / 0.44
        slope = math.hypot(dx, dz)
        r = radius(name) * scale
        if not reserved:
            if r > 0.45 and math.hypot(x - 20, z + 290) < 13:
                return False
            if slope > (0.44 if name in SPECIES else 0.52):
                return False
            if min(sample(g["route"], x, z), sample(g["trail"], x, z)) < r + 5.5:
                return False
        if not inside and any(
            math.hypot(x - px, z - pz) < r + pr + 0.23 for px, pz, pr in neighbors(x, z)
        ):
            return False
        base = wh if support == "water" else gh
        y = base + seat
        normal = None
        if support != "water" and name != "wooden_bridge":
            # Seat the rounded basal tips through the terrain contact plane.
            y -= 0.006
            normal = np.array([-dx, 1, -dz])
            normal /= np.linalg.norm(normal)
            # Subtle changes of grade across larger root systems and flat bases
            # are absorbed into the ground. Upright trees track the local slope.
            if r > 0.45:
                samples = [
                    (r * 0.87 * math.cos(t), r * 0.87 * math.sin(t))
                    for t in np.arange(8) * math.pi / 4
                ]
                residual = min(
                    sample(h, x + a, z + b) - gh - dx * a - dz * b for a, b in samples
                )
                y += min(0, residual) - 0.012
        artdir = "props" if (OUT / "props" / (name + ".glb")).is_file() else "sanctuary"
        path = f"landscape/island-v2/{artdir}/{name}.glb"
        assert (OUT.parents[1] / path).is_file(), path
        role = (
            "world_object"
            if name in FOOD + TOYS + CARE + GARDEN
            or name
            in (
                "bramble_thicket",
                "volcanic_emberstone",
                "hearth_pavilion",
                "lineage_shrine",
                "ancient_mother_tree",
                "sunberry_bush",
                "honey_melon_vine",
                "sweet_root_tuft",
                "meadow_seed_grass",
                "salve_moss_cushion",
                "marsh_reeds",
                "lotus_pad_bloom",
            )
            or name in SPECIES
            else "landscape"
        )
        row = {
            "kind": name,
            "position": [x, round(y, 4), z],
            "scale": round(float(scale), 5),
            "yaw": round(float(yaw), 6),
            "zone": zone,
            "asset": path,
            "role": role,
            "support": support,
        }
        if normal is not None:
            row["ground_normal"] = np.round(normal, 6).tolist()
        if inside:
            row["parent_site"] = (
                "hearth_pavilion" if zone == "nursery" else "garden_bed_wood"
            )
        rows.append(row)
        obstacles[int(x // 12), int(z // 12)].append((x, z, r))
        return True

    def near(name, x, z, zone, limit=8, **kw):
        for i in range(400):
            d = limit * (i / 399) ** 0.5
            if add(
                name, x + d * math.cos(2.4 * i), z + d * math.sin(2.4 * i), zone, **kw
            ):
                return
        raise ValueError((name, x, z, zone))

    def exact(name, x, z, zone, **kw):
        assert add(name, x, z, zone, reserved=True, **kw), (name, x, z)

    exact("wooden_bridge", 15, 130, "emerald_lake", support="abutments")
    exact("ancient_mother_tree", -200, 165, "whispering_woods")
    exact("celestial_sundial_ring", 20, -290, "eagle_crest")
    # Keep the Nursery centre open. Seat nests and the cradle inside the roof,
    # against its two side walls; the front-to-hearth aisle remains clear.
    near("hearth_pavilion", 85, 184, "nursery", limit=9)
    px, _, pz = rows[-1]["position"]
    for name, a, b in [
        ("woven_nest_bed", -1.95, 0.17),
        ("woven_nest_bed", -1.86, 1.76),
        ("egg_incubator_cradle", 2.07, -0.53),
    ]:
        exact(name, px + a, pz + b, "nursery", inside=True)
    for name, x, z in [
        ("lineage_shrine", 105, 185),
        ("wind_chime_arch", 106, 195),
        ("camp_lantern", 90, 187),
        ("stone_dew_bowl", 97, 179),
        ("stitched_ball", 97, 191),
        ("wooden_bell_wheel", 98, 192),
        ("toy_drum", 101, 192),
        ("woven_plush_doll", 92, 188),
        ("lantern_pear_tree", 106, 193),
        ("hearth_oak", 73, 194),
        ("hearth_oak", 110, 175),
        ("hearth_oak", 87, 208),
        ("sunberry_bush", 99, 181),
        ("sunberry_bush", 102, 180),
    ]:
        near(name, x, z, "nursery")
    # The approved five-flagstone module follows the shallow ford's crossfall.
    for i in (0, -1, 1, -2, 2):
        exact(
            "stepping_stones",
            25 + i * 5.88,
            220 + i * 0.61,
            "emerald_lake",
            yaw=-0.10,
            support="ford",
        )
    for k in range(5):
        a = k * tau / 5
        exact(
            "singing_stone_plate",
            -240 + 2.4 * math.cos(a),
            -10 + 2.4 * math.sin(a),
            "sunlit_meadow",
            yaw=a,
        )
    near("rope_swing", -191, 172, "whispering_woods", limit=14)
    near("floating_leaf_boat", 9, 104, "emerald_lake", limit=24, support="water")
    for i in range(12):
        x = 116 + (i % 4) * 3.3
        z = 83 + (i // 4) * 3.2
        near("garden_bed_wood", x, z, "orchard", limit=6)
        x, y, z = rows[-1]["position"]
        normal = rows[-1]["ground_normal"]
        for offset in (-0.56, 0, 0.56):
            exact(GARDEN[1 + i % 4], x + offset, z, "orchard", inside=True, seat=0.194)
            rows[-1]["position"][1] = round(
                y + 0.194 - offset * normal[0] / normal[1], 4
            )
            rows[-1]["ground_normal"] = normal
    for i in range(18):
        t = (i // 2) - 4
        x = -140 + 3.95 * t
        z = 90 + 0.38 * t * t + (3.9 if i % 2 else -4.3)
        near(
            "bramble_thicket",
            x,
            z,
            "bramble_ravine",
            limit=13,
            scale=rng.uniform(0.85, 1.15),
            yaw=rng.uniform(0, tau),
        )
    for zone, x, z in [("amber_terraces", 223, -72), ("ember_basin", 110, -200)]:
        for i in range(8):
            near(
                "volcanic_emberstone",
                x + rng.normal(0, 13),
                z + rng.normal(0, 9),
                zone,
                limit=15,
                scale=rng.uniform(0.75, 1.28),
            )
    for zone, centre, spread, trees, cover, canopy, flora in BIOMES:
        for count, palette, is_tree in [
            (trees, canopy.split(), True),
            (cover, flora.split(), False),
        ]:
            centres = rng.normal(
                centre, np.array(spread) * 0.68, (max(3, count // 10), 2)
            )
            for i in range(count):
                name = str(rng.choice(palette))
                for _ in range(400):
                    c = centres[rng.integers(len(centres))]
                    x, z = rng.normal(c, np.array(spread) * (0.37 if is_tree else 0.19))
                    if (
                        math.hypot(
                            (x - centre[0]) / spread[0], (z - centre[1]) / spread[1]
                        )
                        > 1.9
                    ):
                        continue
                    if name == "lotus_pad_bloom":
                        support = "water"
                    elif name == "marsh_reeds":
                        support = "reed"
                    else:
                        support = "land"
                    if add(
                        name,
                        x,
                        z,
                        zone,
                        rng.uniform(0.77, 1.22),
                        rng.uniform(0, tau),
                        support,
                    ):
                        break
        for name in ("trail_cairn", "mossy_boulder_a", "mossy_boulder_b"):
            angle = rng.uniform(0, tau)
            near(
                name,
                centre[0] + 13 * math.cos(angle),
                centre[1] + 13 * math.sin(angle),
                zone,
                limit=33,
                scale=rng.uniform(0.75, 1.08),
            )
    for i in range(42):
        z = rng.uniform(8, 260)
        coords = np.argwhere(g["river"][int((z + 450) / STEP)] < 17).ravel()
        if len(coords):
            x = rng.choice(coords) * STEP - 450
            for side in (-1, 1):
                add(
                    "river_willow",
                    x + side * rng.uniform(7, 16),
                    z,
                    "emerald_lake",
                    rng.uniform(0.75, 1.12),
                    rng.uniform(0, tau),
                )
    for zone, palette in [
        ("whispering_woods", ["golden_chantrelle", "hearth_acorn"]),
        (
            "bramble_ravine",
            ["venom_puff_shroom", "golden_chantrelle", "salve_moss_sprig"],
        ),
        ("pine_highlands", ["pine_nut_cone"]),
        ("eagle_crest", ["alpine_star_berry"]),
    ]:
        centre = next(row[1] for row in BIOMES if row[0] == zone)
        for i in range(8 if zone == "eagle_crest" else 15):
            x, z = rng.normal(centre, [12, 10])
            near(palette[i % len(palette)], x, z, zone, limit=19)
    for i, row in enumerate(rows):
        row["id"] = f"v2-{i + 1:04d}"
    return rows


tau = math.tau
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-fields", type=Path)
    args = parser.parse_args()
    rows = build(grid(args.cached_fields))
    dest = OUT / "props-v2.json"
    dest.write_text(
        "[\n"
        + ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
        + "\n]\n",
        encoding="utf8",
        newline="\n",
    )
    print(len(rows), Counter(r["zone"] for r in rows), flush=True)

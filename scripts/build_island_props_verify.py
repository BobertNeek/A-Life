"""Validate shipping GLBs, registered digests, placement contacts and dressed routes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from build_island_dressing import BIOMES, grid
from build_island_geology import Glb
from build_island_props import CARE, FLORA, FOOD, GARDEN, ISLAND, PACK, ROOT, TOYS
from build_island_v2 import STEP, ZONES
from build_sanctuary_pack import SPECIES
from scipy import ndimage
from scipy.spatial.transform import Rotation


def graph_routes(h, water, rows):
    a, b, c, d = h[:-1, :-1], h[:-1, 1:], h[1:, 1:], h[1:, :-1]
    slope = np.maximum(np.hypot(b - a, c - b), np.hypot(c - d, d - a)) / STEP
    depth = water - h
    wet = np.maximum.reduce(
        [depth[:-1, :-1], depth[:-1, 1:], depth[1:, 1:], depth[1:, :-1]]
    )
    open_cells = (slope <= np.tan(np.deg2rad(28))) & (wet <= 0.55)
    z, x = np.mgrid[: len(h) - 1, : len(h) - 1] * STEP - 450 + STEP * 0.5
    for row in rows:
        name = row["kind"]
        px, _, pz = row["position"]
        r = (
            1.4
            if name in SPECIES
            else {
                "bramble_thicket": 2.05,
                "mossy_boulder_a": 1.65,
                "mossy_boulder_b": 1.65,
                "volcanic_emberstone": 1.7,
                "ancient_mother_tree": 5.8,
                "hearth_pavilion": 4.8,
                "garden_bed_wood": 1.33,
                "lineage_shrine": 2.2,
                "celestial_sundial_ring": 1.0,
                "trail_cairn": 0.75,
                "wind_chime_arch": 1.35,
                "rope_swing": 1.66,
                "sunberry_bush": 0.70,
                "coastal_shrub": 0.66,
            }.get(name, 0)
        )
        if r:
            radius = r * row["scale"] + 0.62
            # Cells intersecting a solid's padded footprint are closed.
            i = int((px + 450) / STEP)
            j = int((pz + 450) / STEP)
            q = int(radius / STEP) + 2
            block = np.s_[max(0, j - q) : j + q + 1, max(0, i - q) : i + q + 1]
            dx = np.maximum(abs(x[block] - px) - STEP * 0.5, 0)
            dz = np.maximum(abs(z[block] - pz) - STEP * 0.5, 0)
            open_cells[block] &= dx * dx + dz * dz > radius * radius
    components, _ = ndimage.label(open_cells)

    def nearest(px, pz):
        dist = np.where(open_cells, (x - px) ** 2 + (z - pz) ** 2, np.inf)
        ij = np.unravel_index(dist.argmin(), dist.shape)
        return components[ij], dist[ij] ** 0.5

    home = nearest(*ZONES["nursery"])[0]
    for loc, p in ZONES.items():
        component, distance = nearest(*p)
        assert component == home and distance < 10, (loc, component, home, distance)
    return len(ZONES)


def sampled(h, x, z):
    u, v = (x + 450) / STEP, (z + 450) / STEP
    i, j = u.astype(int), v.astype(int)
    u -= i
    v -= j
    a, b, c, d = h[j, i], h[j, i + 1], h[j + 1, i + 1], h[j + 1, i]
    return (
        a
        + (b - a) * np.maximum(u - v, 0)
        + (d - a) * np.maximum(v - u, 0)
        + (c - a) * np.minimum(u, v)
    )


def validate(g):
    rows = json.loads((ISLAND / "props-v2.json").read_text())
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["zone"] for r in rows} == {b[0] for b in BIOMES}
    reg = json.loads(
        (
            ROOT
            / "crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json"
        ).read_text()
    )
    receipts = {r["local_path"]: r for r in reg["entries"]}
    geometry = {}
    counts = {}
    for path in [
        *sorted(PACK.glob("*.glb")),
        *sorted((ISLAND / "sanctuary").glob("*.glb")),
        ISLAND / "surface-detail.glb",
        ISLAND / "props-v2.json",
    ]:
        receipt = receipts[path.relative_to(ROOT).as_posix()]
        raw = path.read_bytes()
        val = 0xCBF29CE484222325
        for b in raw:
            val = ((val ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        assert (
            len(raw) == receipt["size_bytes"]
            and f"fnv1a64:{val:016x}" == receipt["digest"]
        ), path
        if path.suffix != ".glb":
            continue
        glb = Glb(path)
        nd = glb.doc["nodes"]
        levels = []
        for level, scene in enumerate(glb.doc["scenes"]):
            parts = []
            total = 0
            for idx in scene["nodes"]:
                node = nd[idx]
                if "mesh" not in node:
                    continue
                for prim in glb.doc["meshes"][node["mesh"]]["primitives"]:
                    p = glb.attr(prim["attributes"]["POSITION"])
                    f = glb.attr(prim["indices"]).reshape(-1, 3)
                    assert f.min() >= 0 and f.max() < len(p) and np.isfinite(p).all()
                    tri = p[f]
                    area = np.linalg.norm(
                        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
                    )
                    assert area.min() > 1e-12, (path, node["name"], area.min())
                    if "NORMAL" in prim["attributes"]:
                        norm = glb.attr(prim["attributes"]["NORMAL"])
                        assert np.max(abs(np.linalg.norm(norm, axis=1) - 1)) < 0.003, (
                            path,
                            node["name"],
                        )
                        if node["name"].endswith("_meadow"):
                            assert (
                                norm[:, 1].min() > 0.82
                                and "baseColorTexture"
                                not in glb.doc["materials"][prim["material"]][
                                    "pbrMetallicRoughness"
                                ]
                            )
                    total += len(f)
                    parts.append(p)
            if level == 0 and path.stem != "surface-detail":
                geometry[path.stem] = np.concatenate(parts)
            if level == 0:
                counts[path.stem] = total
            levels.append(total)
        if path.stem in FLORA:
            assert len(levels) == 3 and levels[0] > levels[1] >= levels[2], (
                path,
                levels,
            )
            print(path.stem, "LOD triangles", levels, flush=True)
    assert {p.stem for p in PACK.glob("*.glb")} == set(
        FOOD + TOYS + GARDEN + CARE + FLORA
    )
    assert max(counts[n] for n in FOOD) <= 1500
    errors = []
    max_gap = -100.0
    beds = [r for r in rows if r["kind"] == "garden_bed_wood"]
    for row in rows:
        name = row["kind"]
        x, y, z = row["position"]
        assert (ISLAND.parents[1] / row["asset"]).stem == name
        if row["support"] == "water":
            assert abs(y - sampled(g["water"], np.array([x]), np.array([z]))[0]) < 0.002
            continue
        if row.get("parent_site") == "garden_bed_wood":
            bed = min(
                beds,
                key=lambda b: (x - b["position"][0]) ** 2 + (z - b["position"][2]) ** 2,
            )
            bx, by, bz = bed["position"]
            normal = bed["ground_normal"]
            assert abs(x - bx) < 0.57 and abs(z - bz) < 0.001
            soil = by + 0.195 - (x - bx) * normal[0] / normal[1]
            assert -0.003 < y - soil < 0.001
            continue
        if row["zone"] == "nursery":
            assert name not in (
                "venom_puff_shroom",
                "volcanic_emberstone",
                "bramble_thicket",
            )
        q = np.asarray(geometry[name], float) * row["scale"]
        q = Rotation.from_rotvec([0, row["yaw"], 0]).apply(q)
        n = np.array(row.get("ground_normal", [0, 1, 0]))
        axis = np.cross([0, 1, 0], n)
        s = np.linalg.norm(axis)
        if s > 1e-6:
            q = Rotation.from_rotvec(axis * (np.arctan2(s, n[1]) / s)).apply(q)
        floor = sampled(g["h"], x + q[:, 0], z + q[:, 2])
        gap = (y + q[:, 1] - floor).min()
        max_gap = max(max_gap, float(gap))
        if gap > 0.001:
            errors.append((name, row["id"], round(gap, 4)))
    print(
        "Maximum terrain contact gap (m)",
        round(max_gap, 5),
        "outliers",
        errors[:20],
        "count",
        len(errors),
        flush=True,
    )
    assert not errors
    n = graph_routes(g["h"], g["water"], rows)
    print("Connected collision-padded zone access points", n, flush=True)
    for names in (FOOD, GARDEN, FLORA, TOYS, CARE):
        print("Triangles", [(s, counts[s]) for s in names], flush=True)
    print(
        "Surface triangles",
        counts["surface-detail"],
        "placements",
        len(rows),
        "zones",
        Counter(r["zone"] for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-fields", type=Path)
    validate(grid(parser.parse_args().cached_fields))

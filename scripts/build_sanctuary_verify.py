"""Inspect the exported sanctuary triangles, material slots and registry receipts."""

import json

import numpy as np
from build_island_geology import Glb
from build_sanctuary_pack import LANDMARKS, OUT, ROOT, SPECIES
from build_sanctuary_props import terrain_height


def in_box(tris, low, high):
    """Separating-axis triangle / box test, including triangles crossing a face."""
    low = np.array(low)
    high = np.array(high)
    keep = np.all((tris.max(1) > low) & (tris.min(1) < high), axis=1)
    t = tris[keep] - (low + high) * 0.5
    if not len(t):
        return False
    radius = (high - low) * 0.5
    edges = np.roll(t, -1, axis=1) - t
    axes = [np.cross(edges[:, 0], edges[:, 1])]
    axes.extend(np.cross(edges[:, j], v) for j in range(3) for v in np.eye(3))
    hit = np.ones(len(t), bool)
    for axis in axes:
        projection = np.einsum("ijk,ik->ij", t, axis)
        r = np.abs(axis) @ radius
        hit &= (projection.min(1) <= r + 1e-7) & (projection.max(1) >= -r - 1e-7)
    return bool(hit.any())


def covered(roof, xs, ys, height):
    # Vertical ray / triangle intersection above every interior sample.
    a, b, c = roof[:, 0], roof[:, 1], roof[:, 2]
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = abs(det) > 1e-8
    det = np.where(valid, det, 1)
    for x in xs:
        for y in ys:
            qx, qy = x - a[:, 0], y - a[:, 1]
            s = (qx * v[:, 1] - qy * v[:, 0]) / det
            t = (u[:, 0] * qy - u[:, 1] * qx) / det
            good = valid & (s >= -1e-7) & (t >= -1e-7) & (s + t <= 1.000001)
            assert np.any(good & (a[:, 2] + s * u[:, 2] + t * v[:, 2] >= height)), (
                x,
                y,
            )


def verify():
    manifest = (
        ROOT
        / "crates/alife_game_app/assets/production_voxel_v1/production_asset_manifest.json"
    )
    rows = json.loads(manifest.read_text())["entries"]
    checked = set()

    def verify_file(path, prefix):
        if path in checked:
            return
        entries = [
            e for e in rows if e["local_path"] == path.relative_to(ROOT).as_posix()
        ]
        assert len(entries) == 1 and entries[0]["asset_id"].startswith(prefix), path
        data = path.read_bytes()
        digest = 0xCBF29CE484222325
        for b in data:
            digest = ((digest ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        assert entries[0]["digest"] == f"fnv1a64:{digest:016x}" and entries[0][
            "size_bytes"
        ] == len(data), path
        checked.add(path)

    for name in [*SPECIES, "ancient_mother_tree", *LANDMARKS]:
        path = OUT / (name + ".glb")
        verify_file(path, "approved-")
        g = Glb(path)
        # A raw export can still have valid triangles and a matching digest.
        # Check the actual shared textures required by the island renderer.
        for image in g.doc["images"]:
            texture = (path.parent / image["uri"]).resolve()
            assert texture.parent == OUT.parent / "materials", texture
            verify_file(texture, "island-v2-pbr-")
        for mat in g.doc["materials"]:
            orm = mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]
            assert mat["occlusionTexture"]["index"] == orm["index"], name
            for slot, suffix in (
                (orm, "-orm.png"),
                (mat["normalTexture"], "-normal.png"),
            ):
                source = g.doc["textures"][slot["index"]]["source"]
                assert g.doc["images"][source]["uri"].endswith(suffix), name
        counts = []
        assert g.doc["scene"] == 0 and g.doc["scenes"][0]["name"] == "LOD0"
        for index, scene in enumerate(g.doc["scenes"]):
            total = 0
            all_parts = []
            parts = {}
            for node_idx in scene["nodes"]:
                node = g.doc["nodes"][node_idx]
                if "mesh" not in node:
                    assert (
                        name == "hearth_pavilion"
                        and "KHR_lights_punctual" in node["extensions"]
                    )
                    continue
                mesh = g.doc["meshes"][node["mesh"]]
                assert node["name"].endswith(f"_L{index}")
                for p in mesh["primitives"]:
                    attributes = p["attributes"]
                    positions = g.attr(attributes["POSITION"])
                    normal = g.attr(attributes["NORMAL"])
                    assert np.allclose(np.linalg.norm(normal, axis=1), 1, atol=0.002), (
                        node["name"]
                    )
                    uv = g.attr(attributes["TEXCOORD_0"])
                    assert (
                        np.isfinite(positions).all()
                        and np.isfinite(normal).all()
                        and np.isfinite(uv).all()
                    )
                    idx = g.attr(p["indices"]).reshape(-1, 3)
                    assert idx.min() >= 0 and idx.max() < len(positions) and len(idx)
                    material = g.doc["materials"][p["material"]]["name"]
                    if material in ("Oak", "Birch", "Orchard"):
                        # A tight elbow can fold a face back through the
                        # branch even with unit normals and nonzero area.
                        # Caps share the ring's radial normals and V coordinate.
                        side = np.ptp(uv[idx, 1], axis=1) > 0
                        a, b, c = positions[idx[side]].transpose(1, 0, 2)
                        outward = normal[idx[side]].mean(axis=1)
                        assert np.all(
                            (np.cross(b - a, c - a) * outward).sum(axis=1) > 0
                        ), node["name"]
                    # Back to the z-up authoring coordinates.
                    tri = positions[idx][:, :, [0, 2, 1]].astype(float)
                    tri[:, :, 1] *= -1
                    assert np.all(
                        np.linalg.norm(
                            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                            axis=1,
                        )
                        > 1e-9
                    ), node["name"]
                    parts[node["name"]] = tri
                    all_parts.append(tri)
                    total += len(tri)
            counts.append(total)
            collision = np.concatenate(all_parts)
            if name == "ancient_mother_tree":
                assert not in_box(
                    collision, [-1.65, -3.45, 0.115], [1.65, 1.54, 2.535]
                ), "Den interior blocked"
                roof = np.concatenate(
                    [v for k, v in parts.items() if k.startswith("Root_vault_Oak")]
                )
                covered(
                    roof,
                    np.linspace(-1.65, 1.65, 15),
                    np.linspace(-1.9, 1.54, 15),
                    2.535,
                )
            if name == "hearth_pavilion":
                assert not in_box(
                    collision, [-2.55, -2.64, 0.05], [2.55, 1.42, 2.47]
                ), "Pavilion interior blocked"
                roof = np.concatenate(
                    [
                        v
                        for k, v in parts.items()
                        if k.startswith("Thatched_roof_Thatch")
                    ]
                )
                covered(
                    roof,
                    np.linspace(-2.55, 2.55, 17),
                    np.linspace(-2.64, 1.42, 17),
                    2.47,
                )
            if name == "wooden_bridge":
                full = parts["Walkable_deck_Timber_L0"]
                n = np.cross(full[:, 1] - full[:, 0], full[:, 2] - full[:, 0])
                upper = n[:, 2] > 1e-5
                deck = full[upper]
                n = n[upper]
                inclination = np.rad2deg(
                    np.arctan2(np.linalg.norm(n[:, :2], axis=1), n[:, 2])
                )
                assert inclination.max() <= 15 and len(deck) == 110
                end = deck.reshape(-1, 3)
                end = end[abs(abs(end[:, 0]) - 11) < 1e-4]
                gaps = [
                    z + terrain_height(15, 130) - terrain_height(15 + x, 130 - y)
                    for x, y, z in end
                ]
                assert max(np.abs(gaps)) < 0.09
                print(
                    f"Bridge deck {np.ptp(deck[:, :, 0]):.2f} m, maximum slope {inclination.max():.3f} degrees, abutment lip {max(gaps):.3f} m."
                )
            if name == "stepping_stones":
                assert len({k.split("_")[1] for k in parts}) == 5
        if name in SPECIES or name == "ancient_mother_tree":
            assert len(counts) == 3 and counts[0] > counts[1] > counts[2]
            assert "Canopy_" in " ".join(n["name"] for n in g.doc["nodes"])
        if name in ("volcanic_emberstone", "hearth_pavilion", "lantern_pear_tree"):
            assert any(
                max(m.get("emissiveFactor", [0])) >= 0.6 for m in g.doc["materials"]
            )
        print(name, counts, flush=True)
    print(
        f"Verified {len(checked)} models and textures. Den and pavilion clearance and roof coverage passed.",
        flush=True,
    )


if __name__ == "__main__":
    verify()

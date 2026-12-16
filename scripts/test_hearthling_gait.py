"""Check actual foot contacts in each game mesh, including the reduced rigs."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .fit_hearthling import ROOT, arr, read
else:
    from fit_hearthling import ROOT, arr, read


def check_cycle(doc, data, clip, stride, contact):
    nodes = {n["name"]: n for n in doc["nodes"]}
    tracks = {}
    for channel in clip["channels"]:
        target = channel["target"]
        name = doc["nodes"][target["node"]]["name"]
        sampler = clip["samplers"][channel["sampler"]]
        tracks[name, target["path"]] = sampler

    def values(bone, prop):
        return arr(doc, data, tracks[bone, prop]["output"])

    times = arr(doc, data, tracks["Pelvis", "translation"]["input"]).ravel()
    phase = times / times[-1]
    root = Rotation.from_quat(values("Root", "rotation"))
    pelvis = root * Rotation.from_quat(values("Pelvis", "rotation"))
    hips = root.apply(values("Pelvis", "translation"))
    for side, offset in (("L", 0), ("R", 0.5)):
        # Forward kinematics from the exported local tracks, independent of
        # the fitter's inverse kinematics and target path.
        position, rotation = hips, pelvis
        for part in ("Thigh", "Shin", "Foot"):
            bone = f"{part}.{side}"
            position = position + rotation.apply(nodes[bone]["translation"])
            rotation = rotation * Rotation.from_quat(values(bone, "rotation"))
        np.testing.assert_allclose(position[-1], position[0], atol=1e-6)
        np.testing.assert_allclose(
            rotation.as_matrix()[-1], rotation.as_matrix()[0], atol=1e-6
        )
        t = (phase + offset) % 1.0
        planted = t <= contact
        # The ankle must cancel forward travel throughout stance, without
        # sideways skating. The swinging foot must clear the planted sole.
        ground = position[planted, 2] + stride * t[planted]
        np.testing.assert_allclose(ground, ground[0], atol=1e-5)
        np.testing.assert_allclose(position[:, 0], position[0, 0], atol=1e-5)
        assert position[~planted, 1].max() > position[planted, 1].min() + 0.04


class HearthlingGait(unittest.TestCase):
    def test_contacts_and_loops_across_detail_levels(self):
        for suffix in ("", "_elder", "_lod1", "_lod2"):
            doc, data = read((ROOT / f"hearthling{suffix}.glb").read_bytes())
            clips = {clip["name"]: clip for clip in doc["animations"]}
            for name in ("Walk", "Carry walk", "Run"):
                with self.subTest(suffix=suffix, clip=name):
                    stride, contact = (0.704, 0.35) if name == "Run" else (0.36, 0.54)
                    check_cycle(doc, data, clips[name], stride, contact)


if __name__ == "__main__":
    unittest.main()

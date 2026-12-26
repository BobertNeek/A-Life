"""Blend palm, thenar pad, thumb web and fingers into one watertight clay skin.

Used by build_shaper_hand.py. Requires NumPy and scikit-image in host Python.
The field is in the rest space of the Blender armature, in metres.
"""
import json
from pathlib import Path
import sys

import numpy as np
from skimage.measure import marching_cubes


def sculpt(chains, step=.013):
    origin = np.array([-.69, -.51, -.13])
    x, y, z = np.ogrid[-.69:1.24:step, -.51:.46:step, -.13:2.63:step]
    x, y, z = x.astype("f"), y.astype("f"), z.astype("f")

    def merge(a, b, k):
        return np.minimum(a, b) - (.25 / k) * np.maximum(0, k - np.abs(a - b)) ** 2

    def capsule(a, b, r0, r1, depth=1.):
        dx, dy, dz = x - a[0], (y - a[1]) / depth, z - a[2]
        vx, vy, vz = b[0] - a[0], (b[1] - a[1]) / depth, b[2] - a[2]
        t = np.clip((vx * dx + vy * dy + vz * dz) / (vx*vx + vy*vy + vz*vz), 0., 1.)
        d = np.sqrt((dx - t*vx)**2 + (dy - t*vy)**2 + (dz - t*vz)**2)
        return d - (r0 + t * (r1 - r0))

    def fingertip(field, joint, end, radius):
        """Taper from the last knuckle into a pad with a flatter nail side."""
        # Work in the distal bone's frame so the oblique thumb gets the
        # same profile as the fingers. Only sample the box around this tip.
        end = np.asarray(end)
        axis = end - joint
        axis /= np.linalg.norm(axis)
        across = np.array([axis[2], 0., -axis[0]])
        across /= np.linalg.norm(across)
        lo = np.maximum(0, np.floor((end - 4 * radius - origin) / step).astype(int))
        hi = np.ceil((end + 4 * radius - origin) / step).astype(int)
        box = tuple(slice(i, j) for i, j in zip(lo, hi))
        offsets = [v.ravel()[s].astype("f") - float(p) for v, s, p in zip((x, y, z), box, end)]
        dx, dy, dz = np.ix_(*offsets)

        def project(v):
            return (float(v[0])*dx + float(v[1])*dy + float(v[2])*dz) / radius

        u = -project(axis)  # distance back from the fingertip, in pad radii
        side, back = project(across), project(np.cross(axis, across))
        # The pulp sits below the bone. Round off the end lengthwise and
        # let the width increase continuously toward the joint.
        taper = np.clip(u / 2.55, 0., 1.)
        width = .79 + .23 * taper
        cap = np.maximum(0., 1. - (u + .035) / 1.245)
        pad = np.sqrt((side / width)**2 + ((back + .045) / (width*1.055))**2 + cap**2) - 1.
        # A gently arched dorsal plane seats the nail clear of the round end.
        bed = .76 + .145 * (u - 1.1) - .33 * side**2
        pad = -merge(-pad, bed - back, .105)
        blend = np.clip((2.7 - u) / 1.25, 0., 1.)
        field[box] += blend * blend * (3. - 2. * blend) * (radius * pad - field[box])
        return field

    # Taper at the heel, follow the arch of the knuckles and flatten toward
    # the little finger. The concavity opens toward the palm (-Y).
    s = np.clip((z - .05) / 1.16, 0., 1.)
    centre = .027 + .016 * np.sin(np.pi * s) - .026 * (x / .48) ** 2
    width = .32 + .147 * np.sin(s * np.pi * .61)
    depth = .147 + .051 * np.sin(s * np.pi) + .012 * np.cos(2 * np.pi * s)
    high = 1.15 - .7 * (x - .08)**2
    d = .19 * (np.sqrt((x / width)**2 + ((y - centre) / depth)**2
                       + (np.maximum(0., z - high) / .185)**2 + (np.minimum(0., z - .102) / .143)**2) - 1.)
    # Hypothenar pad and the broad, gently convex muscle under the thumb.
    d = merge(d, capsule([-.20,-.037,.37], [-.32,-.03,1.02], .143, .146, .93), .135)
    d = merge(d, capsule([.142,-.05,.404], [.345,-.099,.778], .195, .177), .122)
    thumb = chains["Thumb"]
    base, mcp, ip, tip = thumb
    a = np.array(ip)
    b = np.array(tip)
    axis = (b - a) / np.linalg.norm(b - a)
    last = (b - .107 * axis).tolist()
    d = merge(d, capsule(base, mcp, .197, .15), .14)
    d = merge(d, capsule(mcp, ip, .146, .123), .064)
    d = merge(d, fingertip(capsule(ip, last, .121, .108), ip, tip, .116), .036)
    # Blend a low web into the first metacarpal. It follows both bones when
    # the thumb opposes the index instead of splitting along a hard seam.
    d = merge(d, capsule([.342,.006,1.124], [.612,-.112,.981], .133, .096, .76), .108)
    fingers = np.full(d.shape, 1., dtype="f")
    for name, radius in (("Index", .121), ("Middle", .123), ("Ring", .112), ("Little", .098)):
        root, p1, p2, end = chains[name]
        root, end = np.array(root, dtype="f"), np.array(end, dtype="f")
        axis = (end - root) / np.linalg.norm(end - root)
        t = np.clip(((x-root[0])*axis[0] + (y-root[1])*axis[1] + (z-root[2])*axis[2])
                    / np.linalg.norm(end-root), -.18, 1. - .82 * radius / np.linalg.norm(end-root))
        cx, cy, cz = (root[i] + t * (end[i] - root[i]) for i in range(3))
        r = radius * (1. - .20*t + .059*np.exp(-((t-.44)/.071)**2)
                      + .045*np.exp(-((t-.755)/.072)**2))
        # Leave the middle pad full on the palm side. It compresses where
        # the last joint bends and gives the tip a distinct starting plane.
        cushion = .009 * np.exp(-((t - .59) / .12)**2)
        cy -= .014 * np.sin(t*np.pi) + cushion
        spread = np.sqrt((x-cx)**2 + ((y-cy) / (1.11 + cushion/radius))**2 + (z-cz)**2) - r
        fingers = merge(fingers, fingertip(spread, p2, end, .855 * radius), .006)
        d = merge(d, capsule([root[0] * .73,.04,.675], [root[0],.04,root[2]-.043],
                             .10,.119,1.035), .096)
    d = merge(d, fingers, .113)
    vertices, triangles, _, _ = marching_cubes(d, level=0., spacing=(step,)*3,
                                              gradient_direction="ascent", allow_degenerate=False)
    return vertices + origin, triangles


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    verts, faces = sculpt(json.loads((folder / "skeleton.json").read_text()))
    np.savez(folder / "sculpt.npz", verts=verts, faces=faces)

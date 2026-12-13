"""Prune hidden leaf sprays at export time using the actual leaf transparency."""

import io
from math import pi

import numpy as np
from PIL import Image


def leaf_samples(uv, faces, alpha):
    """Barycentric weights of opaque samples on one folded leaf spray."""
    size = 32
    y, x = np.nonzero(
        np.asarray(alpha.resize((size, size), Image.Resampling.BOX)) > 0.4 * 255
    )
    samples = np.array([(x + 0.5) / size, (y + 0.5) / size, np.ones(len(x))])
    coords = np.column_stack((uv, np.ones(len(uv))))
    weights = np.zeros((len(uv), len(x)))
    for face in faces:
        barycentric = np.linalg.solve(coords[face].T, samples)
        inside = np.all(barycentric >= 0, axis=0)
        weights[np.ix_(face, inside)] = barycentric[:, inside]
    if not len(x) or not np.allclose(weights.sum(axis=0), 1):
        raise ValueError("Leaf texture and spray UV layout disagree")
    return weights


def spray_exposure(points, weights):
    xyz = np.einsum("nvc,vs->cns", points, weights).reshape(3, -1)
    # Each direction measures both sides of the tree. Low angles represent
    # the player under the boughs, high ones include the sun and map view.
    scores = np.zeros(len(points))
    for i in range(16):
        z = (i + 0.5) / 16
        a = i * pi * (3 - np.sqrt(5))
        h = np.sqrt(1 - z * z)
        x, y = np.cos(a), np.sin(a)
        right = x * xyz[1] - y * xyz[0]
        radial = x * xyz[0] + y * xyz[1]
        up = h * xyz[2] - z * radial
        depth = h * radial + z * xyz[2]
        row = np.floor(up / 0.10).astype(int)
        col = np.floor(right / 0.10).astype(int)
        pixel = (row - row.min()) * (np.ptp(col) + 1) + col - col.min()
        for d in (depth, -depth):
            front = np.full(pixel.max() + 1, -np.inf)
            np.maximum.at(front, pixel, d)
            scores += (front[pixel] == d).reshape(len(points), -1).sum(axis=1)
    return scores


def thin_oak(m, texture, sprays_per_twig):
    """Prune only the dense close model. Coarse crowns already use fewer sprays."""
    key = ("Canopy", "hearth_oak")
    *attrs, idx = m.parts[key]
    # Model.spray emits identical UV and index layouts for each folded spray.
    vertex_count = len(attrs[0]) // m.sprays
    points = np.asarray(attrs[0]).reshape(m.sprays, vertex_count, 3)
    uv = np.asarray(attrs[2]).reshape(m.sprays, vertex_count, 2)
    faces = np.asarray(idx).reshape(m.sprays, -1, 3)
    local = faces - vertex_count * np.arange(m.sprays)[:, None, None]
    if not np.all(local == local[0]) or not np.all(uv == uv[0]):
        raise ValueError("Inconsistent oak spray topology")
    alpha = Image.open(io.BytesIO(texture)).getchannel("A")
    weights = leaf_samples(uv[0], local[0], alpha)
    scores = spray_exposure(points, weights).reshape(-1, sprays_per_twig)
    # Require three exposed 10 cm cells per view on average, retaining at
    # least one spray on each terminal twig even in deep shade.
    keep = scores >= 96
    keep[np.arange(len(scores)), scores.argmax(axis=1)] = True
    remapped = local[0] + vertex_count * np.arange(keep.sum())[:, None, None]
    m.parts[key] = (
        *[np.asarray(a)[keep.repeat(vertex_count)] for a in attrs],
        remapped.reshape(-1, 3),
    )

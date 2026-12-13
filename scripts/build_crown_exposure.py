"""Prune hidden leaf sprays at export time using the actual leaf transparency."""

import io
from itertools import pairwise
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


def spray_outline(uv, faces, alpha):
    """Clip the six folded triangles once, retaining their interpolation."""
    mask = np.asarray(alpha)
    y, x = np.nonzero(mask >= 0.30 * 255)
    texels = (np.column_stack((x, y)) + 0.5) / alpha.size
    # Supporting planes around all the leaves, including the fine stem.
    # Leave space for the bilinear footprint and the shadow mip chain.
    angles = np.arange(12) * (pi / 6)
    axes = np.column_stack((np.cos(angles), np.sin(angles)))
    limits = np.max(texels @ axes.T, axis=0) + 0.016
    planes = uv @ axes.T - limits
    # Keep weights on the source vertices. Two triangles meeting at a
    # clipped fold must generate exactly the same point on that fold.
    basis = np.eye(len(uv))
    vertices = {}
    triangles = []
    for face in faces:
        polygon = list(basis[face])
        for plane in planes.T:
            clipped = []
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                da, db = a @ plane, b @ plane
                if da <= 0:
                    clipped.append(a)
                if (da < 0 < db) or (db < 0 < da):
                    clipped.append((da * b - db * a) / (da - db))
            polygon = clipped
        ids = [vertices.setdefault(tuple(w.round(10)), len(vertices)) for w in polygon]
        triangles.extend((ids[0], a, b) for a, b in pairwise(ids[1:]))
    return np.array(list(vertices)), np.array(triangles)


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
    # The shadow maps rasterize every overlapping card, even where the
    # fragment will fail the alpha test. Remove those empty margins at bake
    # time and submit the upper boughs first for early depth rejection.
    outline, faces = spray_outline(uv[0], local[0], alpha)
    order = np.argsort(-points[:, :, 2].mean(axis=1), kind="stable")
    order = order[keep.ravel()[order]]
    clipped = []
    for attr in attrs:
        source = np.asarray(attr).reshape(m.sprays, vertex_count, -1)[order]
        values = outline @ source
        clipped.append(values.reshape(-1, values.shape[-1]))
    clipped[1] /= np.linalg.norm(clipped[1], axis=1, keepdims=True)
    remapped = faces + len(outline) * np.arange(len(order))[:, None, None]
    m.parts[key] = (*clipped, remapped.reshape(-1, 3))

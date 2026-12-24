"""Cut a surface into triangles with no edge longer than a given length."""

from __future__ import annotations

import numpy as np

MOST = 5_000_000  # triangles: more than this would fill the memory of an ordinary computer


class TooFine(ValueError):
    pass


def split_long_edges(vertices, faces, max_edge: float, most: int = MOST) -> tuple[np.ndarray, np.ndarray]:
    """Halve every edge longer than ``max_edge`` until none is left.

    Both triangles beside an edge are cut at the same new point, so a closed
    surface stays closed. Only long edges are cut, so a long thin triangle
    becomes a strip of short ones, not thousands of slivers.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    done, faces = [], np.asarray(faces, dtype=np.int64)
    if not max_edge > 0:
        raise ValueError("max_edge must be more than zero.")
    count = 0
    while len(faces):
        a, b = faces, faces[:, [1, 2, 0]]
        length = np.linalg.norm(vertices[a] - vertices[b], axis=2)
        long = length > max_edge
        cuts = long.sum(axis=1)
        done.append(faces[cuts == 0])
        count += len(done[-1])
        faces, long = faces[cuts > 0], long[cuts > 0]
        if len(faces) == 0:
            break
        if count + len(faces) * 2 > most:
            raise TooFine("The surface is too large for triangles this small.")
        a, b = faces[long], faces[:, [1, 2, 0]][long]
        size = len(vertices)
        _, first, which = np.unique(np.minimum(a, b) * size + np.maximum(a, b), return_index=True, return_inverse=True)
        middle = np.full(faces.shape, -1, dtype=np.int64)
        middle[long] = which.reshape(-1) + size
        vertices = np.vstack([vertices, (vertices[a[first]] + vertices[b[first]]) / 2])
        faces = _cut(vertices, faces, long, middle)
    return vertices, np.vstack(done) if done else faces


def _cut(vertices, faces, long, middle) -> np.ndarray:
    cuts = long.sum(axis=1)
    out = []

    # One long edge: turn it to be first, cut in two.
    rows = np.flatnonzero(cuts == 1)
    if len(rows):
        f, m = _turned(faces[rows], middle[rows], np.argmax(long[rows], axis=1))
        a, b, c, m = f[:, 0], f[:, 1], f[:, 2], m[:, 0]
        out += [np.c_[a, m, c], np.c_[m, b, c]]

    # Two long edges: turn the short one to be last, cut off the corner
    # between the long ones, then split the four-sided rest along its shorter diagonal.
    rows = np.flatnonzero(cuts == 2)
    if len(rows):
        f, m = _turned(faces[rows], middle[rows], (np.argmin(long[rows], axis=1) + 1) % 3)
        a, b, c, p, q = f[:, 0], f[:, 1], f[:, 2], m[:, 0], m[:, 1]
        out.append(np.c_[p, b, q])
        near = (np.linalg.norm(vertices[a] - vertices[q], axis=1) <= np.linalg.norm(vertices[p] - vertices[c], axis=1))[:, None]
        out += [np.where(near, np.c_[a, p, q], np.c_[a, p, c]), np.where(near, np.c_[a, q, c], np.c_[p, q, c])]

    rows = np.flatnonzero(cuts == 3)
    if len(rows):
        (a, b, c), (p, q, r) = faces[rows].T, middle[rows].T
        out += [np.c_[a, p, r], np.c_[p, b, q], np.c_[r, q, c], np.c_[p, q, r]]
    return np.vstack(out)


def _turned(faces, middle, first):
    """The same triangles with corner number ``first`` in front."""
    order = (first[:, None] + np.arange(3)) % 3
    return np.take_along_axis(faces, order, axis=1), np.take_along_axis(middle, order, axis=1)


def small_pieces(corners: np.ndarray, size: float) -> np.ndarray:
    """The same surface as loose triangles of about ``size``, for measuring.

    ``corners`` is (n, 3, 3) and so is the result. Neighbours are not joined
    up. In return a long thin triangle, such as a strip of a round hole, is
    cut across like a ladder and costs only as many pieces as it is long.
    """
    corners = np.asarray(corners, dtype=np.float64)
    out = []
    while len(corners):
        length = np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2)
        fine = length.max(axis=1) <= size
        out.append(corners[fine])
        thin = ~fine & (length.min(axis=1) <= size)
        if thin.any():
            out.append(_ladder(corners[thin], length[thin], size))
        c = corners[~fine & ~thin]
        m = (c + c[:, [1, 2, 0]]) / 2
        corners = np.concatenate([
            np.stack([c[:, 0], m[:, 0], m[:, 2]], axis=1), np.stack([m[:, 0], c[:, 1], m[:, 1]], axis=1),
            np.stack([m[:, 2], m[:, 1], c[:, 2]], axis=1), np.stack([m[:, 0], m[:, 1], m[:, 2]], axis=1),
        ])
    return np.concatenate(out) if out else corners


def _ladder(corners, length, size):
    # The shortest side runs from b to c, and a is the tip opposite.
    order = (np.argmin(length, axis=1)[:, None] + [2, 0, 1]) % 3
    a, b, c = np.take_along_axis(corners, order[:, :, None], axis=1).transpose(1, 0, 2)
    steps = np.maximum(1, np.ceil(length.max(axis=1) / size)).astype(np.int64)
    row = np.repeat(np.arange(len(a)), steps)
    k = np.arange(len(row)) - np.repeat(np.cumsum(steps) - steps, steps)
    low, high = (k / steps[row])[:, None], ((k + 1) / steps[row])[:, None]
    a, ab, ac = a[row], (b - a)[row], (c - a)[row]
    b0, b1, c0, c1 = a + low * ab, a + high * ab, a + low * ac, a + high * ac
    wide = k > 0  # the piece at the tip is a single triangle
    return np.concatenate([np.stack([b0, b1, c1], axis=1), np.stack([b0, c1, c0], axis=1)[wide]])

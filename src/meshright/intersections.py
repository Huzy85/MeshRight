"""Find triangles that cut through other triangles.

Two stages, both plain numpy:
1. Broad phase: put every triangle's bounding box into a grid of cells, and
   only compare triangles that share a cell and whose boxes overlap.
2. Narrow phase: two triangles cross when an edge of one passes through the
   inside of the other (the Moller-Trumbore ray test, limited to the edge).

Triangles that share a corner are skipped, as are exact touches: those are
normal neighbours, not faults.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Compare pairs in batches so memory stays flat on big scans.
BATCH = 500_000
# Give up (and say so) rather than grind through pathological meshes. A clean
# scan needs roughly 40 comparisons per triangle, however big it is.
MAX_PAIRS = 60_000_000
MAX_PAIRS_PER_TRIANGLE = 200
# Most places in the grid to keep track of at once: about 60 bytes each.
MAX_ENTRIES = 30_000_000
WORKERS = min(4, os.cpu_count() or 1)


class TooComplex(RuntimeError):
    """The mesh has too many overlapping candidates to check in reasonable time."""


def _apart(ta: np.ndarray, tb: np.ndarray) -> np.ndarray:
    """Pairs where triangle b lies wholly on one side of triangle a's plane, so they cannot cross.
    Only a clear gap counts; anything close is left for the exact test."""
    normal = np.cross(ta[:, 1] - ta[:, 0], ta[:, 2] - ta[:, 0])
    side = np.einsum("nij,nj->ni", tb - ta[:, :1], normal)
    reach = np.abs(tb - ta[:, :1]).max(axis=(1, 2)) * np.abs(normal).max(axis=1)
    gap = (1e-9 * reach)[:, None]
    return (side > gap).all(axis=1) | (side < -gap).all(axis=1)


def _candidate_pairs(triangles: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs close enough to cross: their boxes overlap, they share no corner
    number, and neither lies wholly on one side of the other."""
    lo = triangles.min(axis=1)
    hi = triangles.max(axis=1)
    sizes = (hi - lo).max(axis=1)
    span = float(np.ptp(np.vstack([lo, hi]), axis=0).max()) or 1.0
    # Twice the usual triangle suits an even mesh. Where a few big triangles
    # sit among many tiny ones, that packs the tiny ones thousands to a cell,
    # so smaller cells are tried as well.
    usual = float(np.mean(sizes)) * 2.0
    for share in (1.0, 0.4, 0.15):
        try:
            return _pairs_in_cells(triangles, faces, lo, hi, span, max(usual * share, 1e-9 * span))
        except TooComplex:
            continue
    return _pairs_by_size(triangles, faces, lo, hi, sizes, span)


def _pairs_by_size(triangles, faces, lo, hi, sizes, span) -> tuple[np.ndarray, np.ndarray]:
    """For a mesh with triangles of very different sizes: a grid for each size,
    in which triangles of that size are compared with each other and with all
    the smaller ones."""
    cell = max(2.0 * float(np.quantile(sizes, 0.01)), 1e-7 * span)
    level = np.ceil(np.log(np.maximum(sizes / cell, 1.0)) / np.log(4.0)).astype(np.int64)
    first, second = [], []
    for k in np.unique(level):
        own, smaller = np.flatnonzero(level == k), np.flatnonzero(level < k)
        rows = np.concatenate([own, smaller])
        a, b = _pairs_in_cells(triangles[rows], faces[rows], lo[rows], hi[rows], span, cell * 4.0**k, len(own))
        first.append(rows[a])
        second.append(rows[b])
    a, b = np.concatenate(first), np.concatenate(second)
    return np.minimum(a, b), np.maximum(a, b)


def _pairs_in_cells(triangles, faces, lo, hi, span, cell, own=None) -> tuple[np.ndarray, np.ndarray]:
    """With ``own``, only pairs with at least one of the first ``own`` triangles."""
    eps = 1e-9 * span
    limit = max(MAX_PAIRS, MAX_PAIRS_PER_TRIANGLE * len(triangles))

    origin = lo.min(axis=0)
    first = np.floor((lo - origin) / cell).astype(np.int64)
    last = np.floor((hi - origin) / cell).astype(np.int64)
    span = last - first + 1
    counts = span.prod(axis=1)
    if counts.sum(dtype=np.float64) > max(MAX_ENTRIES, 8 * len(triangles)):
        raise TooComplex()

    # Every (triangle, cell) combination the triangle's box touches.
    first, span = first.astype(np.int32), span.astype(np.int32)
    owner = np.repeat(np.arange(len(triangles), dtype=np.int32), counts)
    local = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    sy, sz = span[owner, 1], span[owner, 2]
    cx = first[owner, 0] + (local // (sy.astype(np.int64) * sz)).astype(np.int32)
    cy = first[owner, 1] + ((local // sz) % sy).astype(np.int32)
    cz = first[owner, 2] + (local % sz).astype(np.int32)
    base = np.int64(max(last.max() + 2, 2))
    keys = (cx.astype(np.int64) * base + cy) * base + cz
    del local, sy, sz

    order = np.argsort(keys, kind="stable")
    keys, owner = keys[order], owner[order]
    cells = np.stack([cx, cy, cz], axis=1)[order]
    del cx, cy, cz, order
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    group_size = np.diff(np.r_[starts, len(keys)])
    rank = np.arange(len(keys)) - np.repeat(starts, group_size)
    partners = np.repeat(group_size, group_size) - rank - 1
    if own is not None:
        partners[owner >= own] = 0  # they come after the others in every cell: the sort keeps the order
    running = np.cumsum(partners)
    total = int(running[-1])
    if total > limit:
        raise TooComplex()

    def compare(start: int) -> np.ndarray:
        # Pair numbers start..stop, worked out here so that only one batch is
        # held in memory: entry `left` is compared with each later one in its cell.
        number = np.arange(start, min(start + BATCH, total))
        left = np.searchsorted(running, number, side="right")
        right = left + 1 + number - (running[left] - partners[left])
        a, b = owner[left], owner[right]
        overlap_lo = np.maximum(lo[a], lo[b])
        keep = np.flatnonzero(np.all(overlap_lo <= np.minimum(hi[a], hi[b]) + eps, axis=1) & (a != b))
        a, b, left, overlap_lo = a[keep], b[keep], left[keep], overlap_lo[keep]
        fa, fb = faces[a], faces[b]
        neighbours = np.zeros(len(a), dtype=bool)
        for i in range(3):
            for j in range(3):
                neighbours |= fa[:, i] == fb[:, j]
        # Each pair is kept only in the one cell that holds the corner of the
        # overlap, so no pair is counted twice.
        home = np.floor((overlap_lo - origin) / cell).astype(np.int64)
        keep = ~neighbours & np.all(home == cells[left], axis=1)
        a, b = a[keep], b[keep]
        keep = ~_apart(triangles[a], triangles[b])
        a, b = a[keep], b[keep]
        keep = ~_apart(triangles[b], triangles[a])
        a, b = a[keep], b[keep]
        return np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1)

    if total == 0:  # no two triangles share a cell, so nothing can cross
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    batches = range(0, total, BATCH)
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            parts = list(pool.map(compare, batches)) if len(batches) > 1 else [compare(0)]
    except RuntimeError:  # the computer is out of threads: slower, same answer
        parts = [compare(start) for start in batches]
    found = np.concatenate(parts)
    return found[:, 0], found[:, 1]


def _edge_hits(tri_edges: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Does any of the 3 edges in tri_edges (n,3,3) pass through tri (n,3,3)?"""
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    e1 = v1 - v0
    e2 = v2 - v0
    hit = np.zeros(len(tri), dtype=bool)
    for i in range(3):
        p0 = tri_edges[:, i]
        d = tri_edges[:, (i + 1) % 3] - p0
        pvec = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        # Relative to the sizes involved, so the check works the same whether
        # the model is in metres or millimetres.
        scale = np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
        ok = np.abs(det) > 1e-10 * scale
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tvec = p0 - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv
        qvec = np.cross(tvec, e1)
        v = np.einsum("ij,ij->i", d, qvec) * inv
        t = np.einsum("ij,ij->i", e2, qvec) * inv
        # The edge must pass through the triangle, rims included (a crossing
        # can land exactly on an edge), but not merely end on it.
        inside = (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12)
        hit |= ok & inside & (t > 1e-7) & (t < 1 - 1e-7)
    return hit


def _shared_corners(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Corner ids per face where points at the same spot share one id, even when the file
    lists them twice or they differ by a rounding step (a 32-bit STL cannot tell them apart)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    used = np.unique(faces)
    points = vertices[used]
    reach = 1e-6 * max(float(np.ptp(points, axis=0).max()), 1e-12)
    pairs = cKDTree(points).query_pairs(reach, output_type="ndarray")
    if len(pairs) == 0:
        return faces
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
    _, label = connected_components(graph, directed=False)
    ids = np.zeros(len(vertices), dtype=np.int64)
    ids[used] = label
    return ids[faces]


def crossing_pairs(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Pairs of face indices (k, 2) whose triangles cut through each other."""
    if len(faces) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    triangles = np.asarray(vertices, dtype=np.float64)[faces]
    faces = np.asarray(faces)
    a, b = _candidate_pairs(triangles, faces)
    if len(a) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    # Only the corners still in play need the slower search for doubled points.
    corners = np.zeros_like(faces)
    left = np.unique(np.concatenate([a, b]))
    corners[left] = _shared_corners(np.asarray(vertices, dtype=np.float64), faces[left])

    found = []
    for start in range(0, len(a), BATCH):
        ia, ib = a[start:start + BATCH], b[start:start + BATCH]
        fa, fb = corners[ia], corners[ib]
        shares_corner = (fa[:, :, None] == fb[:, None, :]).any(axis=(1, 2))
        ia, ib = ia[~shares_corner], ib[~shares_corner]
        if len(ia) == 0:
            continue
        ta, tb = triangles[ia], triangles[ib]
        hit = _edge_hits(ta, tb) | _edge_hits(tb, ta)
        found.append(np.stack([ia[hit], ib[hit]], axis=1))
    return np.concatenate(found) if found else np.zeros((0, 2), dtype=np.int64)

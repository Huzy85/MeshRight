"""Smooth patches for holes in a surface.

A hole is closed the way P. Liepa describes in "Filling holes in meshes"
(SGP 2003): the flattest triangulation of the rim, cut as fine as the surface
around it, then bent so that it carries on the curve of that surface. The
bending solves the thin plate equation. Old points and triangles never move.
"""

from __future__ import annotations

import numpy as np

from .intersections import TooComplex, crossing_pairs
from .progress import check

LONGEST_RIM = 1000  # edges: a longer rim takes too long to triangulate well
GROW, COARSER = 1.15, 4.0  # patch triangles grow away from the rim, up to this many times
RINGS = 3  # rows of surrounding triangles that steer the patch


class HoleError(RuntimeError):
    """This hole cannot be patched here; the mesh is left as it was."""


# ---------------------------------------------------------------- neighbourhood
def _neighbourhood(vertices, faces, loop):
    """Faces near the rim, renumbered. A vertex where the surface only touches
    itself (two fans of triangles) is split into one copy per fan.

    Returns local faces, local points, and local-to-global vertex numbers."""
    F = np.asarray(faces, dtype=np.int64)
    V = np.asarray(vertices, dtype=np.float64)
    mark = np.zeros(len(V), dtype=bool)
    mark[loop] = True
    for _ in range(RINGS):
        near = mark[F].any(axis=1)
        mark[F[near]] = True
    faces = F[mark[F].any(axis=1)]

    # Split fans: join face corners that share an edge through the vertex.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_f = len(faces)
    corner = np.arange(3 * n_f).reshape(n_f, 3)
    a = faces[:, [0, 1, 2]].ravel()
    b = faces[:, [1, 2, 0]].ravel()
    ca = corner[:, [0, 1, 2]].ravel()
    cb = corner[:, [1, 2, 0]].ravel()
    low = a < b
    k_lo, k_hi = np.where(low, a, b), np.where(low, b, a)
    c_lo, c_hi = np.where(low, ca, cb), np.where(low, cb, ca)
    order = np.lexsort((k_hi, k_lo))
    same = (k_lo[order][1:] == k_lo[order][:-1]) & (k_hi[order][1:] == k_hi[order][:-1])
    p, q = order[:-1][same], order[1:][same]
    i = np.concatenate([c_lo[p], c_hi[p]])
    j = np.concatenate([c_lo[q], c_hi[q]])
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(3 * n_f, 3 * n_f))
    _, label = connected_components(graph, directed=False)
    _, first, local = np.unique(label, return_index=True, return_inverse=True)
    to_global = faces.ravel()[first]
    return local.reshape(n_f, 3), V[to_global], to_global


def _border_loops(faces):
    """Directed border loops of a face list."""
    e = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n = int(faces.max()) + 1
    key = e.min(axis=1) * n + e.max(axis=1)
    _, inv, count = np.unique(key, return_inverse=True, return_counts=True)
    nxt = {}
    for a, b in e[count[inv] == 1].tolist():
        nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        start = next(iter(nxt))
        ring, cur = [], start
        while cur in nxt:
            ring.append(cur)
            step = nxt[cur].pop()
            if not nxt[cur]:
                del nxt[cur]
            cur = step
            if cur == start:
                break
        if cur == start and len(ring) >= 3:
            loops.append(ring)
    return loops


def _wanted_loops(faces, to_global, loop):
    """The local loops that carry edges of the chosen rim."""
    chosen = set(zip(loop, np.roll(loop, -1).tolist()))
    found = []
    for ring in _border_loops(faces):
        g = to_global[ring].tolist()
        if any(edge in chosen for edge in zip(g, g[1:] + g[:1])):
            found.append(ring)
    if not found:
        raise HoleError("That ring is not an open edge of the mesh.")
    return found


# ---------------------------------------------------------------- the patch
def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(length > 0, length, 1.0)


def _angle(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=-1), -1.0, 1.0)))


def _triangulate(P, ring, faces):
    """Liepa's minimal triangulation: smallest worst fold, then smallest area."""
    n = len(ring)
    R = P[ring]
    ids = np.asarray(ring)
    # Normal of the old triangle behind each rim edge.
    tri_n = _unit(np.cross(P[faces[:, 1]] - P[faces[:, 0]], P[faces[:, 2]] - P[faces[:, 0]]))
    owner = {}
    for f, (a, b, c) in enumerate(faces.tolist()):
        owner[(a, b)] = owner[(b, c)] = owner[(c, a)] = f
    rim_n = np.array([tri_n[owner[(ring[i], ring[(i + 1) % n])]] for i in range(n)])
    existing = np.zeros((n, n), dtype=bool)  # diagonals that would double an old edge
    where = {v: i for i, v in enumerate(ring)}
    for a, b in owner:
        if a in where and b in where:
            i, k = sorted((where[a], where[b]))
            if 1 < k - i < n - 1:
                existing[i, k] = True

    worst = np.zeros((n, n))
    area = np.zeros((n, n))
    apex = np.full((n, n), -1)
    normal = np.zeros((n, n, 3))
    scale = 10.0 * np.linalg.norm(np.diff(R, axis=0), axis=1).sum() ** 2
    for i in range(n - 1):
        normal[i, i + 1] = rim_n[i]
    for span in range(2, n):
        if span % 50 == 0:
            check()
        i = np.arange(n - span)[:, None]
        k = i + span
        if span <= 60:
            offs = np.arange(1, span)
        else:  # big rims: only try apexes near the ends and evenly between
            offs = np.unique(np.concatenate([
                np.arange(1, 21), np.arange(span - 20, span),
                np.linspace(21, span - 21, 20).astype(int)]))
        m = i + offs[None, :]
        cross = np.cross(R[k] - R[i], R[m] - R[i])  # winding (i, k, m)
        length = np.linalg.norm(cross, axis=2)
        unit = cross / np.where(length > 0, length, 1.0)[..., None]
        fold = np.maximum(worst[i, m], worst[m, k])
        fold = np.maximum(fold, _angle(unit, normal[i, m]))
        fold = np.maximum(fold, _angle(unit, normal[m, k]))
        if span == n - 1:
            fold = np.maximum(fold, _angle(unit, rim_n[n - 1]))
        total = area[i, m] + area[m, k] + 0.5 * length
        cost = np.floor(fold) + np.minimum(total / scale, 0.999)
        cost[(ids[m] == ids[i]) | (ids[m] == ids[k]) | (length <= 0)] += 1e6
        best = np.argmin(cost, axis=1)
        row = np.arange(n - span)
        ii, kk = row, row + span
        worst[ii, kk] = fold[row, best] + np.where(existing[ii, kk], 1000.0, 0.0)
        area[ii, kk] = total[row, best]
        apex[ii, kk] = m[row, best]
        normal[ii, kk] = unit[row, best]
    out, todo = [], [(0, n - 1)]
    while todo:
        i, k = todo.pop()
        if k - i < 2:
            continue
        m = int(apex[i, k])
        out.append((ring[i], ring[k], ring[m]))
        todo += [(i, m), (m, k)]
    return np.array(out, dtype=np.int64)


def _relax(P, patch, n_vertices, old_keys, rounds=60):
    """Flip inner patch edges until the triangles are as even as they can be."""
    for _ in range(rounds):
        a = patch[:, [0, 1, 2]].ravel()
        b = patch[:, [1, 2, 0]].ravel()
        c = patch[:, [2, 0, 1]].ravel()
        face = np.repeat(np.arange(len(patch)), 3)
        key = np.minimum(a, b) * n_vertices + np.maximum(a, b)
        order = np.argsort(key, kind="stable")
        same = np.flatnonzero(key[order][1:] == key[order][:-1])
        h1, h2 = order[same], order[same + 1]
        u, v, x, y = a[h1], b[h1], c[h1], c[h2]

        def corner(at, p, q):
            return _angle(_unit(P[p] - P[at]), _unit(P[q] - P[at]))

        gain = corner(x, u, v) + corner(y, u, v) - 180.0
        new_key = np.minimum(x, y) * n_vertices + np.maximum(x, y)
        idx = np.flatnonzero((gain > 1e-3) & (x != y))
        idx = idx[~np.isin(new_key[idx], key) & ~np.isin(new_key[idx], old_keys)]
        if not len(idx):
            break
        idx = idx[np.argsort(-gain[idx])]
        idx = idx[np.sort(np.unique(new_key[idx], return_index=True)[1])]
        # Each triangle takes part in one flip per round: its best.
        rank = np.arange(len(idx))
        first = np.full(len(patch), len(idx))
        f1, f2 = face[h1[idx]], face[h2[idx]]
        np.minimum.at(first, f1, rank)
        np.minimum.at(first, f2, rank)
        take = (first[f1] == rank) & (first[f2] == rank)
        idx, f1, f2 = idx[take], f1[take], f2[take]
        patch[f1] = np.column_stack([u[idx], y[idx], x[idx]])
        patch[f2] = np.column_stack([v[idx], x[idx], y[idx]])
    return patch


def _refine(P, patch, sigma, old_keys, big):
    """Add points until the patch triangles are as fine as the surface round
    it, and a little coarser towards the middle of a wide hole."""
    coarsest = COARSER * float(sigma[patch].mean())
    for _ in range(40):
        check()
        corners = P[patch]
        centre = corners.mean(axis=1)
        size = sigma[patch].mean(axis=1)
        reach = np.sqrt(2) * np.linalg.norm(corners - centre[:, None, :], axis=2)
        split = ((reach > size[:, None]) & (reach > sigma[patch])).all(axis=1)
        if not split.any():
            break
        new = len(P) + np.arange(split.sum())
        if len(new) + len(P) > big:
            raise HoleError("The patch would need too many triangles.")
        a, b, c = patch[split].T
        P = np.vstack([P, centre[split]])
        sigma = np.concatenate([sigma, np.minimum(size[split] * GROW, coarsest)])
        patch = np.vstack([patch[~split], np.column_stack([a, b, new]),
                           np.column_stack([b, c, new]), np.column_stack([c, a, new])])
        patch = _relax(P, patch, big, old_keys, rounds=6)
    return P, _relax(P, patch, big, old_keys)


def _fair(P, faces, free, passes=3):
    """Move the free points so the surface bends as evenly as it can."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu

    n = len(P)
    P = P.copy()
    fixed = np.setdiff1d(np.arange(n), free)
    for _ in range(passes):
        i, j, w = [], [], []
        area = np.zeros(n)
        for c in range(3):
            o, a, b = faces[:, c], faces[:, (c + 1) % 3], faces[:, (c + 2) % 3]
            u, v = P[a] - P[o], P[b] - P[o]
            double = np.linalg.norm(np.cross(u, v), axis=1)
            cot = np.clip((u * v).sum(axis=1) / np.maximum(double, 1e-12), -10.0, 10.0)
            i += [a, b]
            j += [b, a]
            w += [0.5 * cot, 0.5 * cot]
            np.add.at(area, o, double / 6.0)
        W = coo_matrix((np.concatenate(w), (np.concatenate(i), np.concatenate(j))), shape=(n, n)).tocsr()
        L = diags(np.asarray(W.sum(axis=1)).ravel()) - W
        M = diags(1.0 / np.maximum(area, np.median(area[area > 0]) * 1e-3))
        rows = L[free]
        A = (rows @ M @ L).tocsc()
        solver = splu(A[:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                      options={"SymmetricMode": True})
        solved = solver.solve(-(A[:, fixed] @ P[fixed]))
        if not np.all(np.isfinite(solved)):
            raise HoleError("The fairing sum could not be solved.")
        P[free] = solved
    return P


def _patch(local_faces, P, rings, bend):
    n_old = len(P)
    edges = local_faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    length = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
    total, count = np.zeros(n_old), np.zeros(n_old)
    np.add.at(total, edges[:, 0], length)
    np.add.at(count, edges[:, 0], 1)
    sigma = total / np.maximum(count, 1)
    big = 4_000_000  # key base; also the most points a patch may reach
    keys = edges.min(axis=1) * big + edges.max(axis=1)
    on_rim = np.zeros(n_old, dtype=bool)
    on_rim[np.concatenate(rings)] = True
    keys = np.unique(keys[on_rim[edges].all(axis=1)])  # a patch can only double an edge between rim points
    patches = []
    for ring in rings:
        if len(ring) > LONGEST_RIM:
            raise HoleError("This hole's rim is too long .")
        patch = _triangulate(P, ring, local_faces)
        P, patch = _refine(P, patch, sigma, keys, big)
        sigma = np.concatenate([sigma, np.full(len(P) - len(sigma), sigma[ring].mean())])
        patches.append(patch)
    patch = np.vstack(patches)
    free = np.arange(n_old, len(P))
    if bend and len(free):
        P = _fair(P, np.vstack([local_faces, patch]), free)
    return P[n_old:], patch


# ---------------------------------------------------------------- choosing the way
def _was_cut(P, faces, ring) -> bool:
    """Whether the rim is a straight cut through a wall, such as the open
    bottom left when the scan table comes off. That needs a flat lid. A patch
    that carried on the walls would bulge out below it."""
    rim = P[ring]
    middle = rim.mean(axis=0)
    _, spread, axes = np.linalg.svd(rim - middle, full_matrices=False)
    if np.abs((rim - middle) @ axes[2]).max() > 0.03 * np.linalg.norm(rim - middle, axis=1).max():
        return False
    beside = faces[np.isin(faces, ring).any(axis=1)]
    across = np.cross(P[beside[:, 1]] - P[beside[:, 0]], P[beside[:, 2]] - P[beside[:, 0]])
    return float(np.abs(across @ axes[2]).sum()) < 0.6 * float(np.linalg.norm(across, axis=1).sum())


def patch_hole(vertices, faces, loop, flat: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """New points and new triangles that close one hole.

    ``loop`` is the rim, as vertex numbers in the direction the triangles
    beside it run. New points are numbered from ``len(vertices)``. With
    ``flat`` the patch is stretched straight across instead of following the
    curve around it. Raises HoleError when no clean patch was found."""
    loop = [int(v) for v in loop]
    near, P, to_global = _neighbourhood(vertices, faces, loop)
    rings = _wanted_loops(near, to_global, loop)
    try:
        old = len(crossing_pairs(P, near))
    except TooComplex as exc:
        raise HoleError("The surface round this hole is too tangled.") from exc
    ways = [False] if flat or any(_was_cut(P, near, ring) for ring in rings) else [True, False]
    for bend in ways:
        try:
            points, patch = _patch(near, P, rings, bend)
        except (np.linalg.LinAlgError, RuntimeError):
            if not bend:
                raise HoleError("No patch was found.") from None
            continue
        try:
            if len(crossing_pairs(np.vstack([P, points]), np.vstack([near, patch]))) > old:
                continue
        except TooComplex:
            continue
        numbering = np.concatenate([to_global, len(vertices) + np.arange(len(points))])
        return points, numbering[patch]
    raise HoleError("Every patch cut through the surface.")

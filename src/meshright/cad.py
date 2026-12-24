"""Getting a mesh ready for a CAD program.

CAD programs open a mesh as a skin of triangles that cannot be edited. Three
things make the next step easier there: a model light enough to convert,
standing square on its axes with a known origin; the sizes and positions of
its flat faces and round holes; and flat outlines to trace and extrude.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from .words import plain

FLAT_CONE = np.radians(10.0)    # triangles this close in direction can belong to one flat face
SMOOTH_WITHIN = np.radians(30.0)  # neighbours this close share their direction, to calm scan noise
CURVE_FACET = np.radians(35.0)   # facets meeting at less than this are a round shape, not flat faces
FLAT_MIN_SHARE = 0.01           # a flat face is at least this share of the whole surface
FLAT_MIN_AREA = 1.0             # ... and at least this many square mm
FLAT_DIRECTIONS = 16
FLAT_PER_DIRECTION = 24
SQUARE_MIN_SHARE = 0.05         # flat faces must cover this much before the model is squared to them
AXIS_SNAP = 0.985               # a direction this close to an axis counts as along it (about 10 degrees)

LEVELS = 25                     # evenly spaced cuts looked at along each axis
ROUND_MIN_POINTS = 8
ROUND_MIN_RADIUS = 0.4
ROUND_FIT = 0.02                # a loop is a circle when its points miss by under this share of the radius
ROUND_SAME = 0.015              # two cuts show the same hole when the radius differs by under this share
ROUND_LEAN = 0.05               # the wall of a hole or shaft may lean this much (about 3 degrees)
ROUND_REFINE = 7                # halvings used to find where a hole starts and ends
ROUND_MOST = 40

OUTLINE_TOLERANCE = 0.02        # mm: outline points closer to the line than this are dropped

AXES = {"x": 0, "y": 1, "z": 2}
# What the two directions of each axis are called, and which way a cut looks.
FACING = (("the left", "the right"), ("the front", "the back"), ("down", "up"))
ALONG = ("left to right", "front to back", "bottom to top")
VIEW = {"z": (0, 1), "y": (0, 2), "x": (1, 2)}


class CadError(ValueError):
    """Something the person can act on, in plain words."""


# ---------------------------------------------------------------- flat faces


@dataclass
class Flat:
    normal: np.ndarray   # unit direction the face looks in
    offset: float        # where it sits along that direction, in mm
    area: float          # square mm
    faces: np.ndarray    # the triangles in it


def _tolerance(mesh: trimesh.Trimesh) -> float:
    """How far a triangle may sit off a flat face and still belong to it."""
    return max(0.05, 0.003 * float(np.linalg.norm(mesh.extents)))


def _small(mesh: trimesh.Trimesh) -> float:
    """1 for ordinary parts, less for very small ones (under 50 mm corner to
    corner), so the smallest sizes looked for shrink with the part."""
    return float(min(1.0, np.linalg.norm(mesh.extents) / 50.0))


def _steady_normals(mesh: trimesh.Trimesh) -> np.ndarray:
    """Triangle directions with scan noise averaged out. Only neighbours that
    already point nearly the same way are averaged, so sharp edges stay sharp."""
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    pairs = np.asarray(mesh.face_adjacency)
    if len(pairs) == 0:
        return normals
    pairs = pairs[np.asarray(mesh.face_adjacency_angles) < SMOOTH_WITHIN]
    weight = np.asarray(mesh.area_faces)[:, None]
    steady = normals
    for _ in range(2):
        total = steady * weight
        np.add.at(total, pairs[:, 0], steady[pairs[:, 1]] * weight[pairs[:, 1]])
        np.add.at(total, pairs[:, 1], steady[pairs[:, 0]] * weight[pairs[:, 0]])
        length = np.linalg.norm(total, axis=1, keepdims=True)
        steady = np.where(length > 1e-12, total / np.maximum(length, 1e-12), normals)
    return steady


def _is_curved(mesh: trimesh.Trimesh, members: np.ndarray, normal: np.ndarray, tol: float) -> bool:
    """Whether a nearly flat group of triangles is really a piece of a round
    surface: a few neighbouring strips of a cylinder, or one facet of one."""
    pairs = np.asarray(mesh.face_adjacency)
    if len(pairs) == 0:
        return False
    angles = np.asarray(mesh.face_adjacency_angles)
    inside = np.zeros(len(mesh.faces), dtype=bool)
    inside[members] = True
    # One facet of a many-sided round shape: much of its edge meets the next
    # facet at a shallow angle. A hexagon's faces meet at 60 degrees and stay.
    rim = inside[pairs[:, 0]] != inside[pairs[:, 1]]
    if rim.any():
        ends = np.asarray(mesh.vertices)[np.asarray(mesh.face_adjacency_edges)[rim]]
        lengths = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
        gentle = (angles[rim] > FLAT_CONE) & (angles[rim] < CURVE_FACET)
        if lengths[gentle].sum() > 0.3 * lengths.sum():
            return True
    # Look one row of triangles past the group as well, wherever the surface
    # carries on smoothly: a lone facet says nothing, its neighbours do.
    smooth = angles < CURVE_FACET
    for _ in range(2):
        reach = smooth & (inside[pairs[:, 0]] != inside[pairs[:, 1]])
        inside[pairs[reach].ravel()] = True
    members = np.flatnonzero(inside)
    if len(members) < 4:
        return False
    # Several strips of a curve: the direction the triangles face changes
    # steadily from one side to the other. On a flat face, scan noise changes
    # it at random, and a rounded edge changes it only at the rim.
    side = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(normal, side)
    weight = np.asarray(mesh.area_faces)[members]
    centre = np.asarray(mesh.triangles_center)[members]
    spot = np.column_stack([centre @ side, centre @ up])
    spot -= np.average(spot, axis=0, weights=weight)
    facing = np.asarray(mesh.face_normals)[members]
    lean = np.column_stack([facing @ side, facing @ up])
    lean -= np.average(lean, axis=0, weights=weight)
    root = np.sqrt(weight)[:, None]
    try:
        bend, *_ = np.linalg.lstsq(spot * root, lean * root, rcond=None)
    except np.linalg.LinAlgError:
        return False
    spread = float((weight[:, None] * lean ** 2).sum())
    if spread <= 1e-12:
        return False
    explained = 1.0 - float((weight[:, None] * (lean - spot @ bend) ** 2).sum()) / spread
    curve = float(np.abs(np.linalg.eigvalsh((bend + bend.T) / 2)).max())
    width = float(np.linalg.norm(spot.max(axis=0) - spot.min(axis=0)))
    return explained > 0.7 and curve * width ** 2 / 8.0 > 0.3 * tol


def flat_faces(mesh: trimesh.Trimesh) -> list[Flat]:
    """The flat faces of the model, largest first.

    Triangles are grouped by the direction they look in, then by where they
    sit along that direction. The narrow strips that make up a round surface
    are flat too, but no flatter than the curve they stand for, so they are
    left out.
    """
    if len(mesh.faces) == 0:
        return []
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    total = float(areas.sum())
    if total <= 0:
        return []
    normals = _steady_normals(mesh)
    true_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    corners = np.asarray(mesh.triangles, dtype=np.float64)
    centres = corners.mean(axis=1)
    tol = _tolerance(mesh)
    smallest = max(FLAT_MIN_SHARE * total, FLAT_MIN_AREA * _small(mesh) ** 2)
    cone = np.cos(FLAT_CONE)

    free = areas > 0
    found: list[Flat] = []
    for _ in range(FLAT_DIRECTIONS):
        idx = np.flatnonzero(free)
        if len(idx) == 0 or areas[idx].sum() < smallest:
            break
        # The direction most of the remaining surface looks in.
        cells, which = np.unique(np.round(normals[idx] * 5).astype(np.int64), axis=0, return_inverse=True)
        votes = np.bincount(which.ravel(), weights=areas[idx], minlength=len(cells))
        seed = idx[which.ravel() == int(np.argmax(votes))]
        direction = (normals[seed] * areas[seed, None]).sum(axis=0)
        for _ in range(3):
            length = np.linalg.norm(direction)
            if length < 1e-12:
                break
            direction = direction / length
            near = idx[normals[idx] @ direction > cone]
            if len(near) == 0:
                break
            direction = (normals[near] * areas[near, None]).sum(axis=0)
        length = np.linalg.norm(direction)
        if length < 1e-12:
            free[seed] = False
            continue
        direction = direction / length
        members = idx[normals[idx] @ direction > cone]
        free[members] = False
        free[seed] = False
        if len(members) == 0 or areas[members].sum() < smallest:
            continue

        heights = corners[members] @ direction  # (n, 3): each corner along the direction
        middle = centres[members] @ direction
        left = np.ones(len(members), dtype=bool)
        for _ in range(FLAT_PER_DIRECTION):
            if areas[members[left]].sum() < smallest:
                break
            low = middle[left].min()
            bins = np.floor((middle[left] - low) / tol).astype(np.int64)
            weight = np.bincount(bins, weights=areas[members[left]])
            # A face can straddle two bins, so judge each bin with its neighbour.
            both = weight + np.append(weight[1:], 0.0)
            start = int(np.argmax(both))
            around = left & (middle >= low + start * tol) & (middle < low + (start + 2) * tol)
            if not around.any():
                break
            level = float(np.average(middle[around], weights=areas[members[around]]))
            on = left & (np.abs(heights - level) < tol).all(axis=1)
            if on.any():
                level = float(np.average(middle[on], weights=areas[members[on]]))
                on = left & (np.abs(heights - level) < tol).all(axis=1)
            area = float(areas[members[on]].sum())
            if area < smallest:
                break
            left &= ~on
            faces = members[on]
            # The face's own direction, from its triangles as they really are.
            own = (true_normals[faces] * areas[faces, None]).sum(axis=0)
            size = np.linalg.norm(own)
            own = own / size if size > 1e-12 else direction
            if _is_curved(mesh, faces, own, tol):
                continue
            found.append(Flat(own, float(np.average(centres[faces] @ own, weights=areas[faces])), area, faces))
    found.sort(key=lambda f: -f.area)
    return found


# ---------------------------------------------------------------- squaring up


def _turn_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest turn that takes direction ``a`` onto direction ``b``."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    axis = np.cross(a, b)
    size = float(np.linalg.norm(axis))
    if size < 1e-12:  # already there (the callers never ask for a half turn)
        return np.eye(4)
    return trimesh.transformations.rotation_matrix(float(np.arctan2(size, a @ b)), axis / size)


def _nearest_axis(direction: np.ndarray, skip: int | None = None) -> np.ndarray:
    sizes = np.abs(direction).copy()
    if skip is not None:
        sizes[skip] = -1.0
    k = int(np.argmax(sizes))
    axis = np.zeros(3)
    axis[k] = 1.0 if direction[k] >= 0 else -1.0
    return axis


def square_up(mesh: trimesh.Trimesh, flats: list[Flat] | None = None) -> tuple[np.ndarray, float]:
    """The turn (4x4) that lines the model's flat faces up with the axes, and
    its size in degrees. The model is turned as little as possible: it stays
    the way up it was. No turn when there are not enough flat faces to go by."""
    flats = flat_faces(mesh) if flats is None else flats
    total = float(mesh.area)
    if not flats or total <= 0:
        return np.eye(4), 0.0
    # Faces looking opposite ways lie along the same line, so they count together.
    lines: list[list] = []
    for f in flats:
        for line in lines:
            if abs(float(line[0] @ f.normal)) > np.cos(FLAT_CONE):
                line[1] += f.area
                break
        else:
            lines.append([f.normal.copy(), f.area])
    lines.sort(key=lambda line: -line[1])
    if lines[0][1] < SQUARE_MIN_SHARE * total:
        return np.eye(4), 0.0

    first = lines[0][0]
    target = _nearest_axis(first)
    turn = _turn_between(first, target)
    main = int(np.argmax(np.abs(target)))
    for direction, _ in lines[1:]:
        turned = turn[:3, :3] @ direction
        if abs(turned[main]) > 0.2:   # not square to the first line
            continue
        turned[main] = 0.0
        turned /= np.linalg.norm(turned)
        turn = _turn_between(turned, _nearest_axis(turned, skip=main)) @ turn
        break
    else:
        # No second flat face: square the outline seen along the first line.
        spin = _outline_spin(mesh, turn, main)
        if spin is not None:
            turn = spin @ turn
    angle = float(np.degrees(np.arccos(np.clip((np.trace(turn[:3, :3]) - 1) / 2, -1, 1))))
    return turn, angle


def _outline_spin(mesh: trimesh.Trimesh, turn: np.ndarray, main: int) -> np.ndarray | None:
    """Turn about axis ``main`` so the smallest box round the outline is square
    to the other two axes. None for a round outline, which has no such box."""
    from scipy.spatial import ConvexHull

    others = [k for k in range(3) if k != main]
    flat = (np.asarray(mesh.vertices) @ turn[:3, :3].T)[:, others]
    try:
        hull = flat[ConvexHull(flat).vertices]
    except Exception:  # noqa: BLE001 - a line or a point has no outline to square
        return None
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.round(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2), 6))
    best, best_area, worst_area = None, np.inf, 0.0
    for a in angles:
        c, s = np.cos(a), np.sin(a)
        spun = hull @ np.array([[c, -s], [s, c]])
        area = float(np.prod(spun.max(axis=0) - spun.min(axis=0)))
        worst_area = max(worst_area, area)
        if area < best_area:
            best, best_area = a, area
    if best is None or worst_area - best_area < 0.02 * worst_area:
        return None
    if best > np.pi / 4:
        best -= np.pi / 2
    axis = np.zeros(3)
    axis[main] = 1.0
    sign = -1.0 if main == 1 else 1.0  # the pair (x, z) runs the other way round y
    return trimesh.transformations.rotation_matrix(-best * sign, axis)


def prepare(mesh: trimesh.Trimesh, target_triangles: int) -> tuple[trimesh.Trimesh, dict]:
    """A copy light enough for a CAD program to convert, squared to its flat
    faces, sitting on zero with the origin under its middle. Returns the copy
    and what was done."""
    before = len(mesh.faces)
    result, held = _lighten(mesh, int(target_triangles))
    result = result.copy()

    # Squared again until it settles: a face that only just counts as flat can
    # shift a little once the model has been turned, and a second run of this
    # tool must find nothing left to do.
    placed = np.eye(4)
    for _ in range(4):
        turn, step = square_up(result)
        if step <= 0.01:
            break
        result.apply_transform(turn)
        placed = turn @ placed
    angle = 0.0
    if not np.allclose(placed, np.eye(4)):
        angle = float(np.degrees(np.arccos(np.clip((np.trace(placed[:3, :3]) - 1) / 2, -1, 1))))
    low, high = result.bounds
    shift = np.array([-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]])
    result.apply_translation(shift)
    placed[:3, 3] += shift
    return result, {
        "placed": placed,
        "before": before,
        "after": len(result.faces),
        "turned": angle,
        "squared": angle > 0.01 or _is_square(result),
        "size": [float(x) for x in result.extents],
        "closed": bool(result.is_watertight),
        "held": held,
    }


def _lighten(mesh: trimesh.Trimesh, target: int) -> tuple[trimesh.Trimesh, bool]:
    """The model with about ``target`` triangles, and whether it had to stop
    short. Pushed too hard, the reducer starts eating holes and edges, most of
    all on flat parts with very little scan noise. So it goes down in steps,
    each one checked against the original, and stops at the last good one."""
    from . import repair

    if len(mesh.faces) <= target * 1.05:
        return mesh, False
    result = _merge_flat(mesh)  # exact, so it goes first
    if len(result.faces) <= target * 1.05:
        return result, False
    allowed = max(0.1 * _small(mesh), 0.5 * _tolerance(mesh))
    points, _ = trimesh.sample.sample_surface(mesh, 20_000, seed=0)

    def close(lighter: trimesh.Trimesh) -> bool:
        return float(np.quantile(repair.distance_to_surface(points, lighter), 0.98)) <= allowed

    closed = mesh.is_watertight
    for _ in range(12):
        count = len(result.faces)
        if count <= target * 1.05:
            return result, False
        step = max(target, count // 2)
        lighter = repair.reduce_detail(result, step)
        good = (len(lighter.faces) < count * 0.97 and (lighter.is_watertight or not closed)
                and close(lighter))
        if not good and step > target:
            # a gentler step before giving up
            lighter = repair.reduce_detail(result, int(count * 0.75))
            good = (len(lighter.faces) < count * 0.97 and (lighter.is_watertight or not closed)
                    and close(lighter))
        if not good:
            return result, True
        result = lighter
    return result, len(result.faces) > target * 1.05


def _merge_flat(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Merge triangles that lie in one plane. The usual reducer stalls on
    surfaces that are perfectly flat and evenly diced, as CAD exports and
    subdivided models are; this clears them without moving the surface by more
    than a couple of thousandths of a millimetre."""
    if not mesh.is_watertight:
        return mesh
    from .cut import _to_manifold, _to_mesh

    try:
        merged = _to_mesh(_to_manifold(mesh).simplify(0.002))
    except Exception:
        return mesh
    return merged if merged.is_watertight and 0 < len(merged.faces) < len(mesh.faces) else mesh


def _is_square(mesh: trimesh.Trimesh) -> bool:
    flats = flat_faces(mesh)
    return bool(flats) and sum(f.area for f in flats) >= SQUARE_MIN_SHARE * float(mesh.area)


# ---------------------------------------------------------------- cutting outlines


@dataclass
class Path:
    points: np.ndarray           # (n, 2), in order
    closed: bool
    segments: np.ndarray         # which cut segments it was built from
    circle: tuple[float, float, float] | None = None  # centre x, centre y, radius


@dataclass
class Outline:
    axis: str
    height: float                # mm above the lowest point along the axis
    span: float                  # how tall the model is along the axis
    paths: list[Path] = field(default_factory=list)
    low: np.ndarray = field(default_factory=lambda: np.zeros(2))
    high: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def circles(self) -> int:
        return sum(1 for p in self.paths if p.circle)


def _chain(segments: np.ndarray, tol: float) -> list[tuple[np.ndarray, bool, np.ndarray]]:
    """Join loose 2D line segments end to end. Each result is the points in
    order, whether they close into a loop, and the segments used."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if len(segments) == 0:
        return []
    ends = segments.reshape(-1, 2)
    pairs = cKDTree(ends).query_pairs(tol, output_type="ndarray")
    count = len(ends)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    _, node = connected_components(graph, directed=False)
    node = node.reshape(-1, 2)
    live = node[:, 0] != node[:, 1]
    at: dict[int, list[int]] = {}
    for s in np.flatnonzero(live):
        at.setdefault(int(node[s, 0]), []).append(int(s))
        at.setdefault(int(node[s, 1]), []).append(int(s))
    place = np.zeros((node.max() + 1, 2))
    place[node.ravel()] = ends

    used = np.zeros(len(segments), dtype=bool)

    def walk(start: int) -> tuple[list[int], list[int]]:
        nodes, segs = [start], []
        here = start
        while True:
            step = next((s for s in at.get(here, ()) if not used[s]), None)
            if step is None:
                return nodes, segs
            used[step] = True
            here = int(node[step, 1] if node[step, 0] == here else node[step, 0])
            nodes.append(here)
            segs.append(step)
            if here == start:
                return nodes, segs

    chains = []
    for s in np.flatnonzero(live):
        if used[s]:
            continue
        nodes, segs = walk(int(node[s, 0]))
        closed = len(nodes) > 2 and nodes[0] == nodes[-1]
        if not closed:
            back_nodes, back_segs = walk(nodes[0])
            nodes = back_nodes[::-1][:-1] + nodes
            segs = back_segs[::-1] + segs
            closed = len(nodes) > 2 and nodes[0] == nodes[-1]
        if closed:
            nodes = nodes[:-1]
        if len(nodes) >= 2:
            chains.append((place[nodes], closed, np.asarray(segs, dtype=np.int64)))
    return chains


def _fit_circle(points: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """Centre, radius, and the usual and worst miss of the best circle
    through the points."""
    x, y = points[:, 0], points[:, 1]
    try:
        a, b, c = np.linalg.lstsq(np.column_stack([x, y, np.ones(len(x))]), -(x * x + y * y), rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    cx, cy = -a / 2, -b / 2
    squared = cx * cx + cy * cy - c
    if not np.isfinite(squared) or squared <= 0:
        return None
    r = float(np.sqrt(squared))
    miss = np.abs(np.hypot(x - cx, y - cy) - r)
    return float(cx), float(cy), r, float(np.sqrt((miss ** 2).mean())), float(miss.max())


def _as_circle(points: np.ndarray, closed: bool, small: float = 1.0) -> tuple[float, float, float] | None:
    if not closed or len(points) < ROUND_MIN_POINTS:
        return None
    fit = _fit_circle(points)
    if fit is None:
        return None
    cx, cy, r, usual, worst = fit
    if (r < ROUND_MIN_RADIUS * small or usual > max(ROUND_FIT * r, 0.02 * small)
            or worst > max(3 * ROUND_FIT * r, 0.06 * small)):
        return None
    # The points must go once round the centre, not bunch on one side.
    angle = np.unwrap(np.arctan2(points[:, 1] - cy, points[:, 0] - cx))
    steps = np.diff(np.append(angle, angle[0] + np.sign(angle[-1] - angle[0]) * 2 * np.pi))
    if abs(abs(angle[-1] - angle[0]) + abs(steps[-1]) - 2 * np.pi) > 0.2 or np.abs(steps).max() > np.pi / 2:
        return None
    return cx, cy, r


def _cut(mesh: trimesh.Trimesh, axis: str, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the model meets the plane at ``level`` along the axis: the 2D
    segments, and the triangle each came from."""
    k = AXES[axis]
    normal = np.zeros(3)
    normal[k] = 1.0
    try:
        lines, faces = trimesh.intersections.mesh_plane(mesh, normal, normal * level, return_faces=True)
    except Exception:  # noqa: BLE001 - trimesh raises on a plane that touches nothing
        return np.zeros((0, 2, 2)), np.zeros(0, dtype=np.int64)
    lines = np.asarray(lines, dtype=np.float64).reshape(-1, 2, 3)
    return lines[:, :, VIEW[axis]], np.asarray(faces, dtype=np.int64)


def _paths(mesh: trimesh.Trimesh, axis: str, level: float) -> tuple[list[Path], np.ndarray]:
    segments, faces = _cut(mesh, axis, level)
    tol = max(1e-6, 1e-7 * float(np.linalg.norm(mesh.extents)))
    small = _small(mesh)
    paths = []
    for points, closed, used in _chain(segments, tol):
        paths.append(Path(points, closed, used, _as_circle(points, closed, small)))
    return paths, faces


def _thin(points: np.ndarray, closed: bool, tol: float) -> np.ndarray:
    """Drop points that sit within ``tol`` of the line through their
    neighbours (Douglas and Peucker's method)."""
    if len(points) < 4:
        return points
    if closed:
        # Split the loop at its two furthest-apart points and thin each half.
        far = int(np.argmax(np.linalg.norm(points - points[0], axis=1)))
        if far == 0:
            return points
        first = _thin(points[: far + 1], False, tol)
        second = _thin(np.vstack([points[far:], points[:1]]), False, tol)
        return np.vstack([first[:-1], second[:-1]])
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        line = points[b] - points[a]
        length = np.linalg.norm(line)
        between = points[a + 1:b] - points[a]
        if length < 1e-12:
            away = np.linalg.norm(between, axis=1)
        else:
            away = np.abs(line[0] * between[:, 1] - line[1] * between[:, 0]) / length
        worst = int(np.argmax(away))
        if away[worst] > tol:
            keep[a + 1 + worst] = True
            stack += [(a, a + 1 + worst), (a + 1 + worst, b)]
    return points[keep]


def outline(mesh: trimesh.Trimesh, axis: str = "z", at: float = 0.5) -> Outline:
    """The outline of the model where a flat cut crosses it. ``axis`` is the
    direction the cut is made across (z cuts level, like a slicer layer), and
    ``at`` is how far along the model the cut sits, from 0 to 1."""
    if axis not in AXES:
        raise CadError("The cut direction must be x, y or z.")
    if len(mesh.faces) == 0:
        raise CadError("There is no model to cut.")
    k = AXES[axis]
    low, high = float(mesh.bounds[0][k]), float(mesh.bounds[1][k])
    span = high - low
    if span <= 0:
        raise CadError("The model has no thickness in that direction.")
    at = float(np.clip(at, 0.0, 1.0))
    # A cut exactly on the top or bottom face touches it without crossing it.
    edge = min(0.001, 0.01 / span) if span > 0.02 else 0.25
    level = low + span * float(np.clip(at, edge, 1 - edge))
    paths, _ = _paths(mesh, axis, level)
    if not paths:
        raise CadError("The cut does not cross the model at that height. Move it up or down.")
    for p in paths:
        if not p.circle:
            p.points = _thin(p.points, p.closed, OUTLINE_TOLERANCE)
    paths = [p for p in paths if p.circle or len(p.points) >= (3 if p.closed else 2)]
    if not paths:
        raise CadError("The cut does not cross the model at that height. Move it up or down.")
    every = np.vstack([
        np.array([[p.circle[0] - p.circle[2], p.circle[1] - p.circle[2]],
                  [p.circle[0] + p.circle[2], p.circle[1] + p.circle[2]]]) if p.circle else p.points
        for p in paths
    ])
    return Outline(axis, level - low, span, paths, every.min(axis=0), every.max(axis=0))


def _number(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def to_dxf(shape: Outline) -> str:
    """The outline as a DXF drawing in millimetres. Round holes are true
    circles; everything else is a polyline. The oldest common DXF layout is
    used (R12), with a note in the header that the units are millimetres."""
    out = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009",
           "9", "$INSUNITS", "70", "4", "9", "$MEASUREMENT", "70", "1", "0", "ENDSEC",
           "0", "SECTION", "2", "ENTITIES"]
    for p in shape.paths:
        if p.circle:
            cx, cy, r = p.circle
            out += ["0", "CIRCLE", "8", "0", "10", _number(cx), "20", _number(cy), "30", "0", "40", _number(r)]
            continue
        out += ["0", "POLYLINE", "8", "0", "66", "1", "70", "1" if p.closed else "0", "10", "0", "20", "0", "30", "0"]
        for x, y in p.points:
            out += ["0", "VERTEX", "8", "0", "10", _number(x), "20", _number(y), "30", "0"]
        out += ["0", "SEQEND", "8", "0"]
    out += ["0", "ENDSEC", "0", "EOF"]
    return "\n".join(out) + "\n"


def to_svg(shape: Outline) -> str:
    """The outline as an SVG drawing at true size in millimetres."""
    pad = 1.0
    width = float(shape.high[0] - shape.low[0]) + 2 * pad
    height = float(shape.high[1] - shape.low[1]) + 2 * pad
    left, top = float(shape.low[0]) - pad, float(shape.high[1]) + pad

    def spot(x: float, y: float) -> str:  # SVG counts down the page
        return f"{_number(x - left)},{_number(top - y)}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_number(width)}mm" height="{_number(height)}mm" '
        f'viewBox="0 0 {_number(width)} {_number(height)}">',
        '<g fill="none" stroke="#000" stroke-width="0.2" stroke-linejoin="round">',
    ]
    for p in shape.paths:
        if p.circle:
            cx, cy, r = p.circle
            parts.append(f'<circle cx="{_number(cx - left)}" cy="{_number(top - cy)}" r="{_number(r)}"/>')
        else:
            path = "M" + " L".join(spot(x, y) for x, y in p.points) + (" Z" if p.closed else "")
            parts.append(f'<path d="{path}"/>')
    parts += ["</g>", "</svg>"]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------- round holes and shafts


@dataclass
class Round:
    axis: str
    hole: bool                   # a hole, or a round shaft or boss
    diameter: float
    centre: tuple[float, float]  # across the other two axes, in the order of VIEW
    start: float                 # where it starts along the axis
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start


def _wall(mesh: trimesh.Trimesh, axis: str, path: Path, faces: np.ndarray) -> tuple[bool, float]:
    """Whether the surface round a circle faces inward (a hole), and how far
    its wall leans from the axis."""
    cx, cy, _ = path.circle
    a, b = VIEW[axis]
    used = faces[path.segments]
    normals = np.asarray(mesh.face_normals)[used]
    middle = np.asarray(mesh.triangles_center)[used]
    outward = np.column_stack([middle[:, a] - cx, middle[:, b] - cy])
    inward = float((normals[:, [a, b]] * outward).sum(axis=1).mean()) < 0
    # A straight wall has no lean anywhere round the circle. A cone or the
    # end of a ball leans the same way all round; a bent tube leans one way on
    # one side and the other way opposite. Both are fitted over every triangle
    # of the loop at once, so the scatter of a noisy scan averages out.
    angle = np.arctan2(outward[:, 1], outward[:, 0])
    along = normals[:, AXES[axis]]
    try:
        steady, cos, sin = np.linalg.lstsq(
            np.column_stack([np.ones(len(angle)), np.cos(angle), np.sin(angle)]), along, rcond=None)[0]
    except np.linalg.LinAlgError:
        return inward, 0.0
    return inward, float(abs(steady) + np.hypot(cos, sin))


def _match(paths: list[Path], cx: float, cy: float, r: float) -> Path | None:
    for p in paths:
        if not p.circle:
            continue
        px, py, pr = p.circle
        near = 0.03 * r
        if abs(pr - r) <= ROUND_SAME * r and abs(px - cx) <= near and abs(py - cy) <= near:
            return p
    return None


def round_features(mesh: trimesh.Trimesh, flats: list[Flat] | None = None) -> list[Round]:
    """Round holes, shafts and bosses that run along one of the three axes.

    The model is cut at many heights along each axis. A circle that shows up
    with the same centre and size in cut after cut is a hole or a shaft; its
    ends are then found by cutting closer and closer to where it stops.
    """
    if len(mesh.faces) == 0:
        return []
    flats = flat_faces(mesh) if flats is None else flats
    found: list[Round] = []
    for axis, k in AXES.items():
        low, high = float(mesh.bounds[0][k]), float(mesh.bounds[1][k])
        span = high - low
        if span <= 0:
            continue
        # Evenly spaced cuts, plus one between each pair of flat faces across
        # this axis: a thin plate would otherwise fall between two cuts.
        levels = list(low + span * (np.arange(LEVELS) + 0.5) / LEVELS)
        steps = sorted({round(float(f.offset * np.sign(f.normal[k])), 3) for f in flats if abs(f.normal[k]) > AXIS_SNAP}
                       | {round(low, 3), round(high, 3)})
        levels += [(a + b) / 2 for a, b in zip(steps, steps[1:]) if b - a > 0.05]
        levels = sorted(v for v in levels if low < v < high)

        cache: dict[float, tuple[list[Path], np.ndarray]] = {}

        def cut(level: float, axis=axis, cache=cache):
            if level not in cache:
                cache[level] = _paths(mesh, axis, level)
            return cache[level]

        groups: list[dict] = []
        for level in levels:
            for p in cut(level)[0]:
                if not p.circle:
                    continue
                cx, cy, r = p.circle
                for g in groups:
                    if _match([g["path"]], cx, cy, r):
                        g["levels"].append(level)
                        break
                else:
                    groups.append({"path": p, "levels": [level]})

        def seen(level: float, cx: float, cy: float, r: float) -> bool:
            return _match(cut(level)[0], cx, cy, r) is not None

        gap = span / LEVELS

        def one(path: Path, seen_at: list[float]) -> Round | None:
            cx, cy, r = path.circle
            ends = []
            for inside, step in ((min(seen_at), -gap), (max(seen_at), gap)):
                outside = float(np.clip(inside + step, low, high))
                # Walk out while the circle is still there, then close in on its end.
                while low < outside < high and seen(outside, cx, cy, r):
                    inside, outside = outside, float(np.clip(outside + step, low, high))
                for _ in range(ROUND_REFINE):
                    half = (inside + outside) / 2
                    if seen(half, cx, cy, r):
                        inside = half
                    else:
                        outside = half
                ends.append((inside + outside) / 2)
            start, end = ends
            if end - start < max(0.2 * _small(mesh), 0.02 * r):
                return None
            # A ball or a cone also shows circles, but its wall leans.
            leaning = False
            hole_votes = []
            for share in (0.25, 0.5, 0.75):
                level = start + (end - start) * share
                paths, faces = cut(level)
                p = _match(paths, cx, cy, r)
                if p is None:
                    continue
                inward, lean = _wall(mesh, axis, p, faces)
                hole_votes.append(inward)
                leaning |= abs(lean) > ROUND_LEAN
            if leaning or not hole_votes:
                return None
            return Round(axis, sum(hole_votes) * 2 > len(hole_votes), 2 * r, (cx, cy), start - low, end - low)

        for g in groups:
            whole = one(g["path"], g["levels"])
            if whole is not None:
                found.append(whole)
                continue
            # A hole across a tube is seen in both walls and not in between:
            # each unbroken run of cuts is then a hole of its own.
            cx, cy, r = g["path"].circle
            seen_at = sorted(g["levels"])
            runs = [[seen_at[0]]]
            for a, b in zip(seen_at, seen_at[1:]):
                if seen((a + b) / 2, cx, cy, r):
                    runs[-1].append(b)
                else:
                    runs.append([b])
            if len(runs) > 1:
                found.extend(part for part in (one(g["path"], run) for run in runs) if part is not None)
    found.sort(key=lambda f: (-f.diameter * f.length))
    return found[:ROUND_MOST]


# ---------------------------------------------------------------- measurements in words


def measure(mesh: trimesh.Trimesh) -> dict:
    """Sizes a CAD drawing needs: the overall size, the flat faces and where
    they sit, and the round holes and shafts with their diameters."""
    if len(mesh.faces) == 0:
        raise CadError("There is no model to measure.")
    flats = flat_faces(mesh)
    rounds = round_features(mesh, flats)
    low = np.asarray(mesh.bounds[0], dtype=np.float64)
    levels: dict[tuple[int, int], list[tuple[float, float]]] = {}
    tilted = 0.0
    for f in flats:
        k = int(np.argmax(np.abs(f.normal)))
        if abs(f.normal[k]) < AXIS_SNAP:
            tilted += f.area
            continue
        side = 1 if f.normal[k] > 0 else 0
        levels.setdefault((k, side), []).append((float(f.offset * np.sign(f.normal[k]) - low[k]), f.area))
    return {
        "size": [float(x) for x in mesh.extents],
        "origin": [float(x) for x in low],
        "square": not flats or float(np.abs(flats[0].normal).max()) > 0.9999,
        "closed": bool(mesh.is_watertight),
        "volume": float(abs(mesh.volume)) if mesh.is_watertight else None,
        "flats": {key: sorted(v) for key, v in levels.items()},
        "tilted_area": tilted,
        "flat_share": float(sum(f.area for f in flats) / mesh.area) if mesh.area > 0 else 0.0,
        "rounds": rounds,
    }


def _area(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{plain(value, 2)}"


def describe(found: dict) -> str:
    """The measurements as a short list in plain words."""
    x, y, z = found["size"]
    lines = [f"Overall size: {x:.2f} mm left to right, {y:.2f} mm front to back, {z:.2f} mm tall."]
    if found["volume"]:
        lines.append(f"Volume: {found['volume'] / 1000:.2f} cm3.")
    lines.append("Every position below is measured from the lowest, leftmost, frontmost point of the model.")

    flats = found["flats"]
    if flats:
        lines.append("")
        lines.append("Flat faces:")
        for (k, side), levels in sorted(flats.items(), key=lambda item: (-item[0][0], -item[0][1])):
            where = ", ".join(f"at {level:.2f} mm ({_area(area)} mm2)" for level, area in levels)
            lines.append(f"Facing {FACING[k][side]}: {where}.")
        if found["tilted_area"] > 0:
            lines.append(f"Sloping flat faces cover another {_area(found['tilted_area'])} mm2. They are not listed.")
    else:
        lines.append("")
        lines.append("No flat faces were found. Smooth a rough scan first, or this may be a shape without any.")

    rounds = found["rounds"]
    lines.append("")
    if rounds:
        lines.append("Round holes and shafts:")
        names = ("left to right", "front to back", "height")
        for r in rounds:
            a, b = VIEW[r.axis]
            kind = "Hole" if r.hole else "Round shaft"
            lines.append(
                f"{kind} {r.diameter:.2f} mm across, running {ALONG[AXES[r.axis]]} for {r.length:.2f} mm "
                f"(from {r.start:.2f} to {r.end:.2f} mm). Centre: {names[a]} {r.centre[0] - found['origin'][a]:.2f} mm, "
                f"{names[b]} {r.centre[1] - found['origin'][b]:.2f} mm."
            )
    else:
        lines.append("No round holes or shafts were found running along the three main directions.")
    if not found["square"]:
        lines.append("")
        lines.append("The largest flat face is tilted, so these figures are approximate. "
                     "Run Prepare for CAD first, then measure again.")
    return "\n".join(lines).replace("-0.00 mm", "0.00 mm")

"""Rebuilding a scanned mechanical part as a clean one, and checking the match.

Like tracing a photo against a window: the scan is the photo, the rebuilt part
is the tracing, and ``compare`` says how far the two are apart.

The rebuild is a short list of ordinary CAD steps. The part is cut into slabs
at each of its level flat faces. Inside one slab the outline does not change,
so each slab is one outline pulled up to a height (an extrude). Round holes
that run in from the sides are then drilled. It suits plates, brackets and
blocky parts. It does not suit sculpted shapes, and says so through the match.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import manifold3d as m3
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from . import cad
from .cad import AXES, VIEW, CadError
from .finer import small_pieces

CIRCLE_SIDES = 96
SLAB_TRIES = (0.5, 0.3, 0.7, 0.15, 0.85)   # where in a slab its outline is looked for
SNAP = np.radians(2.0)                     # an edge this close to an axis is drawn along it
ROUGH_SHARE = 0.25                         # outline corners that zigzag this often mean scan noise
FINENESS = 100                             # the surface is measured in triangles this many to its length
MEASURED = 20_000
NEIGHBOURS = 24


SCULPT_HOW = (
    "Work on it as a mesh in a sculpting program such as Blender (free), Nomad Sculpt or ZBrush: repair it "
    "here first, export it as STL or OBJ, then smooth and reshape it there and export it again for printing. "
    "If you must have a CAD file, the surface has to be redrawn by hand over the scan in a program with "
    "freeform surface tools. That is slow, skilled work, so it is only worth it for a part that will be "
    "changed many times."
)
SCULPT = (
    "This is an organic shape: curved all over, like a figure, a handle moulded to a hand or a natural object. "
    "CAD programs draw with flat faces, straight edges and circles, so they are the wrong tool for it. " + SCULPT_HOW
)


class Organic(CadError):
    """The shape has too little flat surface to be drawn from outlines."""

    def __init__(self, flat_share: float):
        self.flat_share = float(flat_share)
        super().__init__("This shape has no large flat faces, so it cannot be rebuilt from outlines. " + SCULPT)


@dataclass
class Step:
    kind: str                    # "extrude" or "hole"
    axis: str
    start: float                 # mm along the axis, from the lowest point of the part
    end: float
    loops: list[dict] = field(default_factory=list)   # {"circle": (x, y, r)} or {"points": (n, 2)}
    text: str = ""
    at: tuple[float, float] = (0.0, 0.0)              # exactly where it was drawn from and to, in model mm


@dataclass
class Rebuilt:
    axis: str
    steps: list[Step]
    mesh: trimesh.Trimesh
    match: dict
    good: bool


# ---------------------------------------------------------------- the match check


def _away(points: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    """How far each point is from the surface of ``mesh``, in mm.

    The surface is first cut into small triangles, so the triangle nearest to
    a point is always among those whose middles are nearest to it."""
    corners = small_pieces(mesh.triangles, max(float(mesh.extents.max()) / FINENESS, 1e-6))
    middles = corners.mean(axis=1)
    radius = np.linalg.norm(corners - middles[:, None, :], axis=2).max(axis=1)
    reach = float(radius.max())
    tree = cKDTree(middles)
    gaps = np.full(len(points), np.inf)
    todo = np.arange(len(points))
    for k in (NEIGHBOURS, 8 * NEIGHBOURS):
        k = min(k, len(middles))
        far, near = tree.query(points[todo], k=k)
        far, near = far.reshape(len(todo), k), near.reshape(len(todo), k)
        best = gaps[todo]
        # The few nearest first. They rule out most of the others, whose
        # nearest possible point is already further away than that.
        for part in (slice(0, 3), slice(3, k)):
            row, column = np.nonzero(far[:, part] - radius[near[:, part]] < best[:, None])
            if len(row) == 0:
                continue
            at = points[todo[row]]
            closest = trimesh.triangles.closest_point(corners[near[:, part][row, column]], at)
            np.minimum.at(best, row, np.linalg.norm(closest - at, axis=1))
        gaps[todo] = best
        # Sure only when every triangle that could be nearer was looked at.
        todo = todo[far[:, -1] < gaps[todo] + reach]
        if len(todo) == 0 or k == len(middles):
            break
    return gaps


def compare(scan: trimesh.Trimesh, drawn: trimesh.Trimesh) -> dict:
    """How well a drawn part matches a scan. Both ways round, so material that
    is missing from the drawing and material that was added both show up."""
    if len(scan.faces) == 0 or len(drawn.faces) == 0:
        raise CadError("There is nothing to compare.")
    stride = max(1, len(scan.vertices) // MEASURED)
    from_scan = np.asarray(scan.vertices[::stride], dtype=np.float64)
    from_drawn, _ = trimesh.sample.sample_surface(drawn, MEASURED, seed=11)
    points = np.vstack([from_scan, from_drawn])
    gaps = np.concatenate([_away(from_scan, drawn), _away(from_drawn, scan)])
    worst = int(np.argmax(gaps))
    size = float(np.linalg.norm(scan.extents))
    # 0.3 mm says nothing about a part 3 mm tall, and on a big one a step of 0.8 mm is still a step.
    allowed = min(max(min(0.3, 0.01 * size), 0.004 * size), max(0.4, 0.001 * size))
    typical = float(np.median(gaps))
    # Noise is spread out. A flat area that lies off by a steady amount is a feature that got lost.
    steady = 0.5 * allowed
    return {
        "typical": typical,
        "most": float(np.percentile(gaps, 95)),
        "worst": float(gaps[worst]),
        "worst_at": [float(v) for v in points[worst]],
        "allowed": allowed,
        "within": float(np.mean(gaps <= allowed)),
        "off": float(np.mean(gaps > steady)),
    }


# ---------------------------------------------------------------- clean outlines


def _is_rough(points: np.ndarray) -> bool:
    """A scanned edge wobbles left and right; a drawn curve turns one way."""
    if len(points) < 12:
        return False
    ahead = np.roll(points, -1, axis=0) - points
    turn = ahead[:, 0] * np.roll(ahead, -1, axis=0)[:, 1] - ahead[:, 1] * np.roll(ahead, -1, axis=0)[:, 0]
    turn = turn[np.abs(turn) > 1e-12]
    if len(turn) < 8:
        return False
    return float(np.mean(np.sign(turn) != np.sign(np.roll(turn, -1)))) > ROUGH_SHARE


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The straight line through a run of points: a point on it and its direction."""
    middle = points.mean(axis=0)
    if len(points) == 2:
        way = points[1] - points[0]
    else:
        way = np.linalg.svd(points - middle)[2][0]
        if np.dot(way, points[-1] - points[0]) < 0:
            way = -way
    way = way / (np.linalg.norm(way) or 1.0)
    for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        if abs(np.dot(way, axis)) > np.cos(SNAP):
            way = axis * np.sign(np.dot(way, axis))
    return middle, way


def _tidy(points: np.ndarray, tol: float) -> np.ndarray:
    """Straighten a wobbly closed outline: find its real corners, lay a
    straight line through the points of each edge, and put each corner where
    two neighbouring lines cross."""
    kept = cad._thin(points, True, tol)
    # Thinning keeps the point the loop happens to start at, even in the middle of an edge.
    before, after = np.roll(kept, 1, axis=0), np.roll(kept, -1, axis=0)
    span = after - before
    off = np.abs(span[:, 0] * (kept - before)[:, 1] - span[:, 1] * (kept - before)[:, 0])
    off = off / np.maximum(np.linalg.norm(span, axis=1), 1e-12)
    if (off > tol).sum() >= 3:
        kept, off = kept[off > tol], off[off > tol]
    # Two corners a hair apart are one corner; the lines either side find where it is.
    while len(kept) > 3:
        gap = np.linalg.norm(np.roll(kept, -1, axis=0) - kept, axis=1)
        i = int(np.argmin(gap))
        if gap[i] >= 3 * tol:
            break
        j = (i + 1) % len(kept)
        drop = i if off[i] < off[j] else j
        kept, off = np.delete(kept, drop, axis=0), np.delete(off, drop)
    if len(kept) < 3:
        return points
    where, at = [], 0
    for corner in kept:
        while not np.array_equal(points[at], corner):
            at += 1
        where.append(at)
    lines = []
    for i, a in enumerate(where):
        b = where[(i + 1) % len(where)]
        run = points[a:b + 1] if b > a else np.vstack([points[a:], points[:b + 1]])
        lines.append(_fit_line(run))
    corners = []
    for i, corner in enumerate(kept):
        (p, d), (q, e) = lines[i - 1], lines[i]
        cross = d[0] * e[1] - d[1] * e[0]
        meet = corner
        if abs(cross) > 0.05:
            along = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / cross
            meet = p + along * d
            if np.linalg.norm(meet - corner) > 5 * tol:
                meet = corner
        corners.append(meet)
    return np.array(corners)


def _area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _round(cx: float, cy: float, r: float) -> np.ndarray:
    turn = np.linspace(0.0, 2 * np.pi, CIRCLE_SIDES, endpoint=False)
    return np.column_stack([cx + r * np.cos(turn), cy + r * np.sin(turn)])


def _loops(shape: cad.Outline, tol: float) -> list[dict] | None:
    loops = []
    for path in shape.paths:
        if not path.closed:
            return None
        if not path.circle and _area(path.points) < (2 * tol) ** 2:
            continue   # a speck left by scan noise, not part of the outline
        if path.circle:
            loops.append({"circle": tuple(float(v) for v in path.circle)})
        else:
            points = _tidy(path.points, tol) if _is_rough(path.points) else path.points
            loops.append({"points": points})
    return loops


def _section(loops: list[dict]) -> m3.CrossSection:
    rings = [_round(*one["circle"]) if "circle" in one else one["points"] for one in loops]
    return m3.CrossSection([[(float(x), float(y)) for x, y in ring] for ring in rings], m3.FillRule.EvenOdd)


# ---------------------------------------------------------------- the rebuild


def _stand(axis: str) -> np.ndarray:
    """Turns a shape drawn flat and pulled up along z to face along ``axis``."""
    a, b = VIEW[axis]
    turn = np.zeros((3, 4))
    turn[a, 0] = turn[b, 1] = turn[AXES[axis], 2] = 1.0
    return turn


def _levels(mesh: trimesh.Trimesh, flats: list[cad.Flat], k: int) -> list[float]:
    """Where the part changes shape along one axis: its level flat faces.

    On a scan the very lowest and highest points are noise standing proud of
    the real end faces, so the part starts and ends at those faces instead."""
    low, high = float(mesh.bounds[0][k]), float(mesh.bounds[1][k])
    span = high - low
    inner = sorted(float(f.offset * np.sign(f.normal[k])) for f in flats if abs(f.normal[k]) >= cad.AXIS_SNAP)
    inner = [v for v in inner if low <= v <= high]
    margin = max(0.5, 0.05 * span)
    start, end = low, high
    if inner and 0.02 < inner[0] - low <= margin:
        start = inner[0]
    if inner and 0.02 < high - inner[-1] <= margin:
        end = inner[-1]
    close = max(0.1, 0.01 * span)
    levels = [start]
    for value in inner:
        if value - levels[-1] >= close and end - value >= close:
            levels.append(value)
    levels.append(end)
    return levels


def _slab(mesh: trimesh.Trimesh, axis: str, a: float, b: float, tol: float) -> list[dict] | None:
    """The outline of the part between two levels. Several cuts are looked at
    and the middle one by area is used, so a hole drilled in from the side
    does not spoil the outline."""
    k = AXES[axis]
    low, span = float(mesh.bounds[0][k]), float(mesh.extents[k])
    seen = []
    for share in SLAB_TRIES:
        try:
            shape = cad.outline(mesh, axis, (a + (b - a) * share - low) / span)
        except CadError:
            continue
        loops = _loops(shape, tol)
        if loops:
            seen.append((abs(_section(loops).area()), len(seen), loops))
    if not seen:
        return None
    seen.sort(key=lambda one: one[:2])
    return seen[len(seen) // 2][2]


def _words(loops: list[dict]) -> str:
    circles = sum(1 for one in loops if "circle" in one)
    edges = sum(len(one["points"]) for one in loops if "points" in one)
    parts = []
    if edges:
        parts.append(f"{edges} straight edges")
    if circles:
        parts.append(f"{circles} circle" + ("s" if circles != 1 else ""))
    return " and ".join(parts)


def _along(mesh: trimesh.Trimesh, flats: list[cad.Flat], rounds: list[cad.Round], axis: str, tol: float):
    k = AXES[axis]
    levels = _levels(mesh, flats, k)
    low = levels[0]
    scan = m3.Manifold(m3.Mesh(np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.uint32)))
    if scan.status() != m3.Error.NoError:
        scan = None
    steps: list[Step] = []
    shape = m3.Manifold()
    for a, b in zip(levels[:-1], levels[1:]):
        loops = _slab(mesh, axis, a, b, tol)
        if not loops:
            continue
        slab = m3.Manifold.extrude(_section(loops), b - a).translate([0.0, 0.0, a]).transform(_stand(axis))
        shape = shape + slab
        steps.append(Step("extrude", axis, a - low, b - low, loops,
                          f"Draw an outline of {_words(loops)} and pull it from {a - low:.2f} to {b - low:.2f} mm.", (float(a), float(b))))
    if not steps:
        return None
    drilled: dict[str, list] = {}
    for r in rounds:
        if not r.hole or r.axis == axis:
            continue
        j = AXES[r.axis]
        far = float(mesh.bounds[0][j])
        # The far end of a hole already drilled right across is the same drilling.
        if any(np.hypot(c[0] - r.centre[0], c[1] - r.centre[1]) < 0.25 * r.diameter for c in drilled.get(r.axis, [])):
            continue
        circle = _section([{"circle": (r.centre[0], r.centre[1], r.diameter / 2)}])

        def bore(start: float, end: float):
            return m3.Manifold.extrude(circle, end - start).translate([0.0, 0.0, start]).transform(_stand(r.axis))

        # A scan's hole wall stops a little short of the face it comes out of.
        # Where only a thin skin is left past an end, the hole goes through.
        reach = max(0.6, 4 * tol)
        start, end = r.start + far, r.end + far   # a Round is measured from the model's low side
        across = False
        if (shape ^ bore(start - reach, start)).volume() < 0.9 * bore(start - reach, start).volume():
            start -= reach
        if (shape ^ bore(end, end + reach)).volume() < 0.9 * bore(end, end + reach).volume():
            end += reach
        # A hole across a tube shows as two short holes, and a scan can lose one
        # of them. Where the scan has no material anywhere along the hole's
        # line, it is drilled right across.
        if scan is not None:
            lo, hi = float(mesh.bounds[0][j]) - 1.0, float(mesh.bounds[1][j]) + 1.0
            core = m3.Manifold.extrude(_section([{"circle": (r.centre[0], r.centre[1], 0.35 * r.diameter)}]),
                                       hi - lo).translate([0.0, 0.0, lo]).transform(_stand(r.axis))
            if (scan ^ core).volume() < 0.03 * (shape ^ core).volume():
                start, end = lo, hi
                across = True
        if across:
            drilled.setdefault(r.axis, []).append(r.centre)
        shape = shape - bore(start - 0.01, end + 0.01)
        deep = "right through" if across else f"{r.length:.2f} mm deep"
        steps.append(Step("hole", r.axis, start - far, end - far,
                          [{"circle": (r.centre[0], r.centre[1], r.diameter / 2)}],
                          f"Drill a {r.diameter:.2f} mm hole from the side, {deep}.", (float(start - 0.01), float(end + 0.01))))
    data = shape.to_mesh()
    if len(data.tri_verts) == 0:
        return None
    # Joining corners that lie close together could open it: it comes closed as it is.
    return steps, trimesh.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=False)


def rebuild(mesh: trimesh.Trimesh) -> Rebuilt:
    """Draw the part again from clean outlines and round holes, trying each of
    the three directions and keeping the one that matches the scan best."""
    if len(mesh.faces) == 0:
        raise CadError("There is no model to rebuild.")
    if not mesh.is_watertight:
        raise CadError("The model has holes in its surface. Run Make Solid first, then rebuild it.")
    flats = cad.flat_faces(mesh)
    if not flats or sum(f.area for f in flats) < cad.SQUARE_MIN_SHARE * float(mesh.area):
        raise Organic(sum(f.area for f in flats) / float(mesh.area) if flats else 0.0)
    if float(np.abs(flats[0].normal).max()) < cad.AXIS_SNAP:
        raise CadError("The model is not standing square. Run Prepare for CAD first, then rebuild it.")
    rounds = cad.round_features(mesh, flats)
    tol = max(0.05, 0.003 * float(mesh.extents.max()))
    best: Rebuilt | None = None
    for axis in AXES:
        made = _along(mesh, flats, rounds, axis, tol)
        if made is None:
            continue
        steps, drawn = made
        match = compare(mesh, drawn)
        one = Rebuilt(axis, steps, drawn, match, verdict(match) == "reliable")
        if best is None or _rank(one) < _rank(best):
            best = one
    if best is None:
        raise CadError("No outline could be drawn from this model.")
    return best


def score(match: dict) -> int:
    """The CAD score, 0 to 100: the share of the surface that the rebuilt part
    gets right. A part with one area badly out cannot score in the top band."""
    points = int(100 * match["within"])
    if match["worst"] > 2 * match["allowed"] or match["off"] > 0.02:
        points = min(points, 94)
    return points


def verdict(match: dict) -> str:
    """``reliable`` from 95, ``partly`` from 70, otherwise ``no``."""
    points = score(match)
    return "reliable" if points >= 95 else "partly" if points >= 70 else "no"


def _rank(made: Rebuilt) -> tuple:
    return -score(made.match), round(made.match["worst"], 2), round(made.match["most"], 2), len(made.steps)


def describe(made: Rebuilt) -> str:
    match = made.match
    grade = verdict(match)
    x, y, z = match["worst_at"]
    lines = [f"CAD score: {score(match)} out of 100."]
    if grade == "reliable":
        lines.append("Yes, this part can be rebuilt reliably. The clean version matches the scan all over.")
    elif grade == "partly":
        lines.append("Partly. Most of this part can be rebuilt, but one area does not match the scan.")
    else:
        lines.append("No, this shape cannot be rebuilt reliably from outlines and round holes.")
    lines.append(f"Rebuilt in {len(made.steps)} step" + ("s" if len(made.steps) != 1 else "") + ":")
    lines += [f"{i}. {step.text}" for i, step in enumerate(made.steps, 1)]
    lines.append(
        f"Match with the scan: typically {match['typical']:.2f} mm apart, 95% of the surface within "
        f"{match['most']:.2f} mm, worst spot {match['worst']:.2f} mm."
    )
    if grade == "partly":
        lines.append(
            f"The mismatch is around {x:.1f} mm across, {y:.1f} mm back, {z:.1f} mm up, where "
            f"{100 * (1 - match['within']):.0f}% of the surface is more than {match['allowed']:.2f} mm out. "
            "Something there is not an outline or a round hole, such as a slope, a rounded edge or a hole at an "
            "angle. Add that feature in a CAD program, or ask the AI helper to work through it with you."
        )
    elif grade == "no":
        lines.append(
            f"Only {100 * match['within']:.0f}% of the surface is within {match['allowed']:.2f} mm. "
            "A shape that is mostly curved is a job for sculpting software, not CAD. " + SCULPT_HOW
        )
    return "\n".join(lines)


def check(mesh: trimesh.Trimesh) -> dict:
    """Can this model become a CAD part? Gives the score, the verdict and what
    to do next, without changing the model."""
    try:
        made = rebuild(mesh)
    except Organic as exc:
        points = min(69, int(100 * exc.flat_share))
        return {"score": points, "verdict": "no", "made": None,
                "text": f"CAD score: {points} out of 100.\nNo, this cannot be turned into a CAD part reliably.\n"
                        f"Only {100 * exc.flat_share:.0f}% of its surface is flat.\n" + SCULPT}
    return {"score": score(made.match), "verdict": verdict(made.match), "made": made, "text": describe(made)}

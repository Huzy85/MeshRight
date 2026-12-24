"""Actions: every change MeshRight can make to a model.

Each action is a named function with simple, checked inputs. The browser
buttons, batch mode, scripts and an optional AI assistant all go through this
one list, so they can only ever do what a person could do by clicking.

An action takes a mesh and returns a new mesh plus a short plain-English
receipt. It never changes the mesh it was given, which is what makes undo safe.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh

from .finer import TooFine, split_long_edges
from .words import plain

AXES = {"x": 0, "y": 1, "z": 2}
UNIT_FACTORS = {"inches": 25.4, "centimetres": 10.0, "metres": 1000.0, "micrometres": 0.001}


class ActionError(ValueError):
    """The action cannot run with these inputs. The message is shown to the user."""


@dataclass
class Param:
    name: str
    kind: str  # "number", "choice", "boolean", "text", "points" (a list of [x, y, z]) or "numbers" (a flat list)
    description: str
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    default: Any = None


@dataclass
class Action:
    name: str
    title: str
    description: str
    params: list[Param]
    run: Callable[..., tuple[trimesh.Trimesh, str]]
    # True when the action only moves, turns, mirrors or scales the model, so
    # its triangles keep their order and any surface faults stay the same.
    keeps_shape: bool = False

    def describe(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "params": [
                {k: v for k, v in vars(p).items() if v not in (None, ())} for p in self.params
            ],
        }


REGISTRY: dict[str, Action] = {}
log = logging.getLogger("meshright")


def action(name: str, title: str, description: str, params: list[Param] | None = None, keeps_shape: bool = False):
    def register(func):
        REGISTRY[name] = Action(name, title, description, params or [], func, keeps_shape)
        return func

    return register


# No number sent to an action, and no point of a result, may be further than
# this from the centre (a kilometre). Larger values are typing mistakes and
# would break the export (infinite coordinates).
LIMIT_MM = 1_000_000.0

# A photo sent for photo-guided repair arrives as base64 text. 40 million
# characters is a 30 MB file, well above a phone camera's JPEG (3 to 15 MB);
# 64 megapixels keeps the working memory for the outline under a gigabyte.
PHOTO_MAX_CHARS = 40_000_000
PHOTO_MAX_PIXELS = 64_000_000
PHOTO_MAX_MISS = 0.03  # clicked spots may miss by this share of the photo's longer side
PHOTO_MAX_HOLE = 600  # edge segments around the biggest hole photo repair fills
SEAM_KEY = "seam"  # where a joined piece meets the main model
WOUND_RINGS = 3  # rows of triangles beside a wound that are smoothed


def _clean_params(act: Action, raw: dict) -> dict:
    unknown = set(raw) - {p.name for p in act.params}
    if unknown:
        raise ActionError(f"'{act.title}' does not take: {', '.join(sorted(unknown))}.")
    clean = {}
    for p in act.params:
        value = raw.get(p.name, p.default)
        if value is None:
            raise ActionError(f"'{act.title}' needs a value for {p.name}.")
        if p.kind == "number":
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ActionError(f"{p.name} must be a number.") from None
            if not np.isfinite(value) or abs(value) > LIMIT_MM:
                raise ActionError(f"{p.name} must be a normal number, between -{plain(LIMIT_MM, 7)} and {plain(LIMIT_MM, 7)}.")
            if p.minimum is not None and value < p.minimum:
                raise ActionError(f"{p.name} must be at least {plain(p.minimum, 7)}.")
            if p.maximum is not None and value > p.maximum:
                raise ActionError(f"{p.name} must be at most {plain(p.maximum, 7)}.")
        elif p.kind == "points":
            try:
                value = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                raise ActionError(f"{p.name} must be a list of [x, y, z] points.") from None
            if value.ndim != 2 or value.shape[1] != 3 or not np.all(np.isfinite(value)) or np.abs(value).max(initial=0) > LIMIT_MM:
                raise ActionError(f"{p.name} must be a list of [x, y, z] points.")
            if p.minimum is not None and len(value) < p.minimum:
                raise ActionError(f"Pick at least {plain(p.minimum, 7)} points.")
            if p.maximum is not None and len(value) > p.maximum:
                raise ActionError(f"Pick at most {plain(p.maximum, 7)} points.")
        elif p.kind == "numbers":
            try:
                value = np.asarray(value, dtype=np.float64).ravel()
            except (TypeError, ValueError, OverflowError):
                raise ActionError(f"{p.name} must be a list of numbers.") from None
            if not np.all(np.isfinite(value)) or np.abs(value).max(initial=0) > LIMIT_MM:
                raise ActionError(f"{p.name} must be a list of normal numbers.")
            if p.minimum is not None and len(value) < p.minimum:
                raise ActionError(f"{p.name} needs at least {plain(p.minimum, 7)} numbers.")
            if p.maximum is not None and len(value) > p.maximum:
                raise ActionError(f"{p.name} can have at most {plain(p.maximum, 7)} numbers.")
        elif p.kind == "text":
            value = str(value)
            if not value:
                raise ActionError(f"{p.name} is missing.")
            if len(value) > (p.maximum or 200):
                raise ActionError(f"{p.name} is too long.")
        elif p.kind == "boolean":
            if isinstance(value, str):
                value = value.strip().lower() in ("1", "true", "yes", "on")
            value = bool(value)
        elif p.kind == "choice":
            value = str(value).lower()
            if value not in p.choices:
                raise ActionError(f"{p.name} must be one of: {', '.join(p.choices)}.")
        clean[p.name] = value
    return clean


def run_action(mesh: trimesh.Trimesh, name: str, params: dict | None = None) -> tuple[trimesh.Trimesh, str]:
    act = REGISTRY.get(name)
    if act is None:
        raise ActionError(f"Unknown action '{name}'.")
    clean = _clean_params(act, params or {})
    from . import colour

    mesh = colour.real(mesh)  # a heat map is only a view: steps work on the real model
    from .progress import Cancelled, report
    from .repair import RepairError

    report()  # a step cancelled before it started does not start
    try:
        result, receipt = act.run(mesh.copy(), **clean)
    except (ActionError, MemoryError, Cancelled):
        raise
    except RepairError as exc:
        raise ActionError(str(exc)) from exc
    except Exception as exc:  # geometry libraries fail in many ways on odd shapes
        log.warning("Action %s failed: %r", name, exc)
        raise ActionError(
            f"'{act.title}' could not be done on this model. It may be too thin, too small or too damaged "
            "for this step. Try Clean up or Make Solid first. Your model is unchanged."
        ) from exc
    if len(result.faces) == 0:
        raise ActionError("That would leave nothing of the model, so it was not done.")
    verts = np.asarray(result.vertices)
    if not np.isfinite(verts).all() or np.abs(verts).max(initial=0) > LIMIT_MM * 10:
        raise ActionError("That would put the model impossibly far away or make it impossibly big, so it was not done.")
    if "scanner" in mesh.metadata:  # where the scan came from stays known
        result.metadata["scanner"] = mesh.metadata["scanner"]
    if name not in ("join_piece", "seam_polish"):  # any other step may move or redraw the join
        result.metadata.pop(SEAM_KEY, None)
    return colour.carry(mesh, result), receipt


def _mm(value: float) -> str:
    return f"{plain(value, 4)} mm"


def _size(mesh: trimesh.Trimesh) -> str:
    return " × ".join(f"{plain(v, 4)}" for v in mesh.extents) + " mm"


# ---------------------------------------------------------------- transforms

AXIS = Param("axis", "choice", "Which direction: x (left-right), y (front-back) or z (up-down).", choices=("x", "y", "z"))


@action(
    "move",
    "Move",
    "Moves the model to a different position. Enter how far to shift it in each direction.",
    [
        Param("x", "number", "How far to move it left (negative) or right (positive), in mm.", default=0.0),
        Param("y", "number", "How far to move it towards you (negative) or away (positive), in mm.", default=0.0),
        Param("z", "number", "How far to move it down (negative) or up (positive), in mm.", default=0.0),
    ],
    keeps_shape=True,
)
def move(mesh, x, y, z):
    mesh.apply_translation((x, y, z))
    return mesh, f"Moved by {plain(x, 7)}, {plain(y, 7)}, {plain(z, 7)} mm"


@action(
    "rotate",
    "Rotate",
    "Spins the model around one of its three axes, turning it in place.",
    [AXIS, Param("degrees", "number", "How many degrees to turn it. Positive spins anticlockwise, negative spins clockwise.", minimum=-360, maximum=360)],
    keeps_shape=True,
)
def rotate(mesh, axis, degrees):
    direction = np.zeros(3)
    direction[AXES[axis]] = 1.0
    matrix = trimesh.transformations.rotation_matrix(np.radians(degrees), direction, mesh.bounds.mean(axis=0))
    mesh.apply_transform(matrix)
    return mesh, f"Rotated {degrees:g}° around {axis.upper()}"


@action(
    "scale",
    "Scale",
    "Makes the model bigger or smaller by the same amount in every direction, so it keeps its shape.",
    [Param("factor", "number", "How much bigger or smaller: 2 doubles it, 0.5 halves it, 1 leaves it the same.", minimum=1e-6, maximum=1e6)],
    keeps_shape=True,
)
def scale(mesh, factor):
    before = _size(mesh)
    mesh.apply_scale(factor)
    return mesh, f"Scaled ×{plain(factor, 7)}: {before} → {_size(mesh)}"


@action(
    "resize",
    "Set size",
    "Sets the model to an exact size along one side. Everything else scales with it to keep the shape.",
    [AXIS, Param("size_mm", "number", "The exact size you want that side to be, in millimetres.", minimum=1e-3, maximum=1e6)],
    keeps_shape=True,
)
def resize(mesh, axis, size_mm):
    current = float(mesh.extents[AXES[axis]])
    if current <= 0:
        raise ActionError(f"The model has no size along {axis.upper()}, so it cannot be resized that way.")
    factor = size_mm / current
    mesh.apply_scale(factor)
    return mesh, f"Set {axis.upper()} size to {_mm(size_mm)} (×{plain(factor, 4)}); now {_size(mesh)}"


@action(
    "convert_units",
    "Fix units",
    "Fixes a model that looks the wrong size because it was saved in the wrong units. Pick what units the file used and MeshRight rescales it to the correct real-world size.",
    [Param("from_units", "choice", "The units the file was saved in. Pick whichever one makes the model the wrong size.", choices=tuple(UNIT_FACTORS))],
    keeps_shape=True,
)
def convert_units(mesh, from_units):
    factor = UNIT_FACTORS[from_units]
    mesh.apply_scale(factor)
    return mesh, f"Converted from {from_units} to millimetres (×{plain(factor, 7)}); now {_size(mesh)}"


@action(
    "mirror",
    "Mirror",
    "Flips the model to create its exact opposite side, like holding it up to a mirror. Useful for making a left part from a right one.",
    [AXIS],
    keeps_shape=True,
)
def mirror(mesh, axis):
    matrix = np.eye(4)
    matrix[AXES[axis], AXES[axis]] = -1.0
    centre = mesh.bounds.mean(axis=0)
    mesh.apply_translation(-centre)
    # trimesh flips the triangles of a mirrored mesh so it keeps facing outwards
    mesh.apply_transform(matrix)
    mesh.apply_translation(centre)
    return mesh, f"Mirrored along {axis.upper()}"


@action(
    "place_on_bed",
    "Put on bed",
    "Sits the model flat on the ground and centres it, ready to send to the slicer.",
    keeps_shape=True,
)
def place_on_bed(mesh):
    from . import orient

    return orient.place_on_bed(mesh), "Centred on the bed and placed on its surface"


@action(
    "set_origin",
    "Set origin",
    "Moves the model so a chosen spot sits at zero on all three axes. Useful before measuring it or taking it into CAD. The shape does not change.",
    [
        Param("where", "choice", "Which spot goes to zero: centre (the middle of the model), corner (its lowest left front corner) or bottom_centre (the middle of its underside).", choices=("centre", "corner", "bottom_centre"), default="bottom_centre"),
    ],
    keeps_shape=True,
)
def set_origin(mesh, where):
    low, high = mesh.bounds
    spot = (low + high) / 2
    if where == "corner":
        spot = low.copy()
    elif where == "bottom_centre":
        spot[2] = low[2]
    mesh.apply_translation(-spot)
    words = {"centre": "the middle of the model", "corner": "its lowest left front corner", "bottom_centre": "the middle of its underside"}
    return mesh, f"Moved the model so {words[where]} is at zero"


@action(
    "set_bottom",
    "Set the bottom",
    "Turns the model so the side you choose faces down, then sits it on the bed.",
    [
        Param("down_x", "number", "Which direction should face down: x part of the direction."),
        Param("down_y", "number", "Which direction should face down: y part of the direction."),
        Param("down_z", "number", "Which direction should face down: z part of the direction."),
    ],
    keeps_shape=True,
)
def set_bottom(mesh, down_x, down_y, down_z):
    from . import orient

    if np.linalg.norm([down_x, down_y, down_z]) == 0:
        raise ActionError("The down direction cannot be zero.")
    return orient.set_bottom(mesh, (down_x, down_y, down_z)), "Turned to the chosen bottom and put on the bed"


@action(
    "lay_flat",
    "Lay flat on points",
    "Click three or more spots on the bottom of the model and MeshRight rotates it so those spots all touch the bed. More points give a more accurate result when the surface is rough.",
    [Param("points", "points", "Click spots on the part of the model that should touch the bed.", minimum=3, maximum=500)],
    keeps_shape=True,
)
def lay_flat(mesh, points):
    from . import orient

    spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    if len(spread) < 2 or spread[1] < 1e-6 * max(spread[0], 1e-12):
        raise ActionError("The points are in a line. Pick points spread out over the bottom.")
    return orient.lay_flat_on_points(mesh, points), f"Laid flat on a plane through {len(points)} points and put on the bed"


@action(
    "cut_flat_bottom",
    "Cut a flat bottom",
    "Slices a thin layer off the bottom and seals it flat, so the model stands steadily and sticks to the print bed.",
    [Param("cut_mm", "number", "How much to slice off the bottom, in mm. A small amount (0.5–2 mm) is usually enough.", minimum=0.05, maximum=10000)],
)
def cut_flat_bottom(mesh, cut_mm):
    from . import orient

    if cut_mm >= mesh.extents[2]:
        raise ActionError("That cut would remove the whole model.")
    try:
        result = orient.cut_flat_bottom(mesh, cut_mm)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc
    return result, f"Cut {cut_mm:g} mm off the bottom and sealed it flat"


@action(
    "add_flat_base",
    "Add a flat base",
    "Adds a flat foot to a rounded bottom so the model stands steadily on the print bed, without cutting anything off.",
    [Param("depth_mm", "number", "How tall the flat foot is, in mm. Higher gives a more stable base.", minimum=0.05, maximum=10000)],
)
def add_flat_base(mesh, depth_mm):
    from . import orient

    if depth_mm >= mesh.extents[2]:
        raise ActionError("The base cannot be as tall as the model.")
    try:
        result = orient.add_flat_base(mesh, depth_mm)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc
    return result, f"Added a {depth_mm:g} mm flat base; nothing was cut off"


# ---------------------------------------------------------------- repairs

@action(
    "make_printable",
    "Make it printable",
    "Does everything a scan needs before printing in one go: takes off the scan table if there is one, deletes stray bits, "
    "closes every opening, repairs the surface and puts the model on the bed. If the model is still broken it is rebuilt as one solid.",
    [Param("keep_flat", "boolean", "The wide flat part at the bottom belongs to the model. Leave it off to have it removed as a scan table.", default=False)],
)
def make_printable(mesh, keep_flat):
    from . import ready

    return ready.make_printable(mesh, keep_flat=bool(keep_flat))


@action(
    "cleanup",
    "Clean up",
    "One-click repair that tidies the model and gets it ready to print: it deletes stray bits, fills holes, fixes surfaces that poke through themselves, and removes unnecessary detail.",
    [
        Param("remove_loose_pieces", "boolean", "Remove tiny floating bits that are not part of the main model.", default=True),
        Param("fill", "boolean", "Fill in holes on the surface.", default=True),
        Param("fix_crossing", "boolean", "Fix areas where the surface folds back through itself.", default=True),
        Param("reduce", "boolean", "Reduce the number of triangles on very large scans so the slicer stays fast.", default=True),
        Param(
            "close_open_edge", "boolean",
            "Also close a large opening that looks intentional, like the open back of a face scan. Leave off unless you want everything closed.",
            default=False,
        ),
        Param(
            "preset", "choice",
            "quick = fewest triangles (fastest to slice), balanced = best all-round, detail = keeps every triangle, flexible = for bendy filament like TPU.",
            choices=("quick", "balanced", "detail", "flexible"), default="balanced",
        ),
    ],
)
def cleanup(mesh, remove_loose_pieces, fill, fix_crossing, reduce, close_open_edge, preset):
    from . import repair

    return repair.cleanup(mesh, remove_loose_pieces, fill, fix_crossing, reduce, close_open_edge, preset)


@action(
    "make_solid",
    "Make Solid",
    "Rebuilds a heavily broken model as one clean, solid shell. Use this when Clean up is not enough. It starts fresh rather than patching.",
    [
        Param(
            "detail_mm", "number",
            "Smallest detail to keep, in mm. 0 lets MeshRight decide. Higher values smooth out fine detail but give a cleaner result on very rough scans.",
            minimum=0, maximum=50, default=0.0,
        ),
    ],
)
def make_solid(mesh, detail_mm):
    from . import ready, repair

    try:
        solid, said = repair.make_solid(mesh, detail_mm)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc
    return solid, said + (". The hollow inside was filled" if ready._filled_inside(mesh, solid) else "")


# ---------------------------------------------------------------- editing

def _inside_loop(points: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Even-odd test: which 2D points are inside the closed loop."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    x1, y1 = loop[:, 0], loop[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    for ax, ay, bx, by in zip(x1, y1, x2, y2):
        crosses = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = ax + (y - ay) * (bx - ax) / (by - ay)
        inside ^= crosses & (x < at)
    return inside


def lasso_faces(mesh: trimesh.Trimesh, lasso, view, eye, facing_only: bool) -> np.ndarray:
    matrix = np.asarray(view, dtype=np.float64).reshape(4, 4).T  # three.js is column-major
    centres = mesh.triangles_center
    clip = np.c_[centres, np.ones(len(centres))] @ matrix.T
    in_front = clip[:, 3] > 1e-9
    screen = clip[:, :2] / np.where(in_front, clip[:, 3], 1.0)[:, None]
    selected = in_front & _inside_loop(screen, np.asarray(lasso, dtype=np.float64).reshape(-1, 2))
    if facing_only:
        towards_eye = np.asarray(eye, dtype=np.float64) - centres
        selected &= np.einsum("ij,ij->i", mesh.face_normals, towards_eye) > 0
    return np.flatnonzero(selected)


@action(
    "erase_area",
    "Erase an area",
    "Draw a loop around any part of the surface and delete everything inside it, like cutting out a section with scissors. Use Clean up afterwards to close the opening.",
    [
        Param("lasso", "numbers", "The loop you drew on screen, as x, y pairs.", minimum=6, maximum=4000),
        Param("view", "numbers", "The viewer's camera matrix (sent automatically by the browser).", minimum=16, maximum=16),
        Param("eye", "numbers", "Where the camera is in the model (sent automatically by the browser).", minimum=3, maximum=3),
        Param("facing_only", "boolean", "Only erase the side facing you. Leaves the back side untouched.", default=True),
    ],
)
def erase_area(mesh, lasso, view, eye, facing_only):
    if len(lasso) % 2:
        raise ActionError("The loop must be a list of x, y pairs.")
    chosen = lasso_faces(mesh, lasso, view, eye, facing_only)
    if len(chosen) == 0:
        raise ActionError("Nothing is inside that loop. Draw it around part of the model.")
    if len(chosen) == len(mesh.faces):
        raise ActionError("That would erase the whole model.")
    keep = np.ones(len(mesh.faces), dtype=bool)
    keep[chosen] = False
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    return mesh, f"Erased {len(chosen):,} triangles"


@action(
    "part_from_area",
    "Make a part from an area",
    "Draw a loop around any area and MeshRight builds a solid piece that fits it exactly: a pad, a grip, a cover or a snap-on shell.",
    [
        Param("lasso", "numbers", "The loop you drew on screen, as x, y pairs.", minimum=6, maximum=4000),
        Param("view", "numbers", "The viewer's camera matrix (sent automatically by the browser).", minimum=16, maximum=16),
        Param("eye", "numbers", "Where the camera is in the model (sent automatically by the browser).", minimum=3, maximum=3),
        Param("facing_only", "boolean", "Only use the side facing you.", default=True),
        Param("thickness_mm", "number", "How thick the new part should be, in mm.", minimum=0.4, maximum=100, default=3.0),
        Param("side", "choice", "outside = sits on top of the surface; inside = sits behind it.", choices=("outside", "inside"), default="outside"),
        Param("gap_mm", "number", "Small gap between the part and the surface so it can slide on and off, in mm. 0.2 suits most prints.", minimum=0, maximum=5, default=0.2),
    ],
)
def part_from_area(mesh, lasso, view, eye, facing_only, thickness_mm, side, gap_mm):
    from . import repair

    if len(lasso) % 2:
        raise ActionError("The loop must be a list of x, y pairs.")
    chosen = lasso_faces(mesh, lasso, view, eye, facing_only)
    if len(chosen) == 0:
        raise ActionError("Nothing is inside that loop. Draw it around part of the model.")
    patch = mesh.submesh([chosen], append=True)
    # Keep the biggest connected patch: stray bits caught by the loop would
    # become loose crumbs.
    labels = trimesh.graph.connected_component_labels(patch.face_adjacency, node_count=len(patch.faces))
    biggest = np.argmax(np.bincount(labels, weights=patch.area_faces))
    patch.update_faces(labels == biggest)
    patch.remove_unreferenced_vertices()
    outside = side == "outside"
    try:
        part = repair.thicken(patch, thickness_mm, outward=outside, gap_mm=gap_mm if outside else 0.0)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc
    if not part.is_watertight or not part.is_winding_consistent or part.volume <= 0:
        raise ActionError("The surface here is too tangled to build a part on. Press Make it printable first, then try again.")
    where = f"on the outside with a {gap_mm:g} mm gap" if outside else "behind the surface"
    return part, f"Made a {thickness_mm:g} mm part from the selected area, fitting {where}"


@action(
    "erase_piece",
    "Erase a piece",
    "Removes a separate chunk that is not connected to the main model, for example the table or stand the object was sitting on when scanned. The main model is never removed this way.",
    [Param("point", "numbers", "Click anywhere on the piece you want to remove.", minimum=3, maximum=3)],
)
def erase_piece(mesh, point):
    from scipy.spatial import cKDTree

    _, face = cKDTree(mesh.triangles_center).query(point)
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    piece = labels == labels[face]
    sizes = np.bincount(labels)
    if len(sizes) == 1 or piece.sum() == sizes.max():
        raise ActionError("That is the main model. To remove part of it, use Erase an area.")
    mesh.update_faces(~piece)
    mesh.remove_unreferenced_vertices()
    return mesh, f"Erased a separate piece ({int(piece.sum()):,} triangles)"


@action(
    "thicken",
    "Give it thickness",
    "Turns a flat or open surface (like a face scan or relief) into a solid shell you can print. The front surface stays as it is; the thickness is added to the back.",
    [Param("thickness_mm", "number", "How thick to make it, in mm. 2 mm suits most face scans and reliefs.", minimum=0.2, maximum=100, default=2.0)],
)
def thicken(mesh, thickness_mm):
    from . import repair

    try:
        shell = repair.thicken(mesh, thickness_mm)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc
    return shell, f"Gave the surface {thickness_mm:g} mm of thickness"


@action(
    "merge_scan",
    "Merge another scan",
    "Combines two scans of the same object into one. Click three or more matching spots on each scan and MeshRight lines them up and joins them together.",
    [
        Param("scan", "text", "The id of the second scan you uploaded.", maximum=64),
        Param("added_points", "points", "The matching spots on the scan you are adding.", minimum=3, maximum=50),
        Param("base_points", "points", "The same spots on this model, in the same order.", minimum=3, maximum=50),
        Param("fuse", "boolean", "Join both scans into one solid surface after aligning.", default=True),
    ],
)
def merge_scan(mesh, scan, added_points, base_points, fuse):
    from . import merge

    entry = merge.PENDING.get(scan)
    if entry is None:
        raise ActionError("That scan is no longer open. Please add it again.")
    name, added = entry
    try:
        return merge.merge(mesh, added, name, added_points, base_points, fuse)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "join_piece",
    "Join a broken piece back",
    "Sticks a broken-off piece back onto the main model. Click three matching spots on the break surface of each part and MeshRight snaps them together.",
    [
        Param("scan", "text", "The id of the broken piece you uploaded.", maximum=64),
        Param("added_points", "points", "Three or more spots on the break surface of the piece.", minimum=3, maximum=50),
        Param("base_points", "points", "The matching spots on the break surface of the main model, in the same order.", minimum=3, maximum=50),
    ],
)
def join_piece(mesh, scan, added_points, base_points):
    from . import mate, merge

    entry = merge.PENDING.get(scan)
    if entry is None:
        raise ActionError("That piece is no longer open. Please add it again.")
    name, piece = entry
    try:
        return mate.join_piece(mesh, piece, name, added_points, base_points)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "combine_models",
    "Combine with another model",
    "Brings two models together: add one on top of the other, cut the shape of one out of the other, or keep only the part where they overlap.",
    [
        Param("scan", "text", "The id of the second model you uploaded.", maximum=64),
        Param("placement", "numbers", "Where to position the second model (a 4×4 placement matrix, sent by the browser).", minimum=16, maximum=16),
        Param("how", "choice", "join = add them together, subtract = cut the second one's shape out of the first, overlap = keep only where they share space.", choices=("join", "subtract", "overlap"), default="join"),
    ],
)
def combine_models(mesh, scan, placement, how):
    from . import combine, merge

    entry = merge.PENDING.get(scan)
    if entry is None:
        raise ActionError("That model is no longer open. Please add it again.")
    name, added = entry
    try:
        return combine.combine(mesh, added, name, combine.placement(placement), how)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "make_bust",
    "Make a bust",
    "Turns a head or head-and-shoulders scan into a finished bust: closes the neck, trims the bottom flat, and adds a display base.",
    [
        Param("height_mm", "number", "How tall the finished bust should be, including the base, in mm.", minimum=10, maximum=2000, default=100),
        Param("base", "choice", "The shape of the base: round, square, or no base.", choices=("round", "square", "none"), default="round"),
    ],
)
def make_bust(mesh, height_mm, base):
    from . import bust

    try:
        return bust.make_bust(mesh, height_mm, base)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "sculpt",
    "Sculpt",
    "Paint over the surface with a brush to smooth bumps, flatten an area, or push the surface in or out. The effect fades away at the edge of the brush.",
    [
        Param("stroke", "points", "The path the brush took across the surface.", minimum=1, maximum=2000),
        Param("radius_mm", "number", "How wide the brush is, in mm. Bigger affects a larger area.", minimum=0.05, maximum=10000),
        Param("brush", "choice", "smooth = soften rough spots, flatten = level an area, push_out = raise the surface, push_in = dent it inward.", choices=("smooth", "flatten", "push_out", "push_in"), default="smooth"),
        Param("strength", "choice", "How strong the effect is: light, medium or strong.", choices=("light", "medium", "strong"), default="medium"),
    ],
)
def sculpt(mesh, stroke, radius_mm, brush, strength):
    from . import sculpt as sculpting

    try:
        return sculpting.brush(mesh, stroke, radius_mm, brush, strength)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "reduce_detail",
    "Reduce detail",
    "Cuts down the number of triangles so the file is smaller and slicers stay fast. The shape stays the same. Only detail too fine for a printer to show is lost.",
    [Param("triangles", "number", "About how many triangles to keep. 100,000–300,000 suits most prints; go higher to keep more surface detail.", minimum=1000, maximum=10_000_000, default=300_000)],
)
def reduce_detail(mesh, triangles):
    from . import repair

    before = len(mesh.faces)
    target = int(triangles)
    if before <= target:
        return mesh, f"Already {before:,} triangles; nothing to reduce"
    reduced = repair.reduce_detail(mesh, target)
    moved = repair.describe_change(repair.surface_change(mesh, reduced))
    return reduced, f"Reduced detail from {before:,} to {len(reduced.faces):,} triangles; {moved}"


@action(
    "smooth_scan",
    "Smooth scan noise",
    "Removes the rough, speckled texture that scanners and photogrammetry leave on the surface. Heavy smoothing gives a cleaner result but can soften fine details.",
    [Param("strength", "choice", "How much smoothing to apply: light keeps the most detail, heavy gives the cleanest surface.", choices=("light", "medium", "heavy"), default="medium")],
)
def smooth_scan(mesh, strength):
    import trimesh.smoothing as sm

    from . import repair

    iters = {"light": 5, "medium": 12, "heavy": 25}[strength]
    # On a model of few, big triangles the same passes eat into the shape:
    # go easier until it keeps its size.
    while True:
        result = repair.join_corners(mesh)  # split corners would tear apart when smoothed
        sm.filter_taubin(result, lamb=0.5, nu=0.53, iterations=iters)
        if np.all(result.extents >= 0.95 * mesh.extents):
            break
        if iters == 1 and np.all(result.extents >= 0.9 * mesh.extents):
            break
        if iters == 1:
            raise ActionError("This model has too few triangles to smooth without losing its shape. Nothing was changed.")
        iters = max(1, iters // 2)
    moved = repair.describe_change(repair.surface_change(mesh, result))
    return result, f"Applied {strength} smoothing ({iters} passes); {moved}"


@action(
    "remove_base",
    "Remove scan table",
    "Detects and removes the flat surface the object was sitting on when it was scanned: the table, turntable or sheet of paper that shows up at the bottom of the model.",
    [Param("margin_mm", "number", "How high above the table surface to make the cut, in mm. 0.5 mm avoids accidentally cutting into the model.", minimum=0.0, maximum=10.0, default=0.5)],
)
def remove_base(mesh, margin_mm):
    if mesh.extents[2] < 2:
        raise ActionError("The model is thinner than 2 mm, so there is no table to find.")
    base_z = _table_height(mesh)
    if base_z is None:
        raise ActionError("No flat table was found under the model. If the object is not sitting on a flat surface, this step is not needed.")
    cut_z = base_z + float(margin_mm)
    if cut_z >= mesh.bounds[1][2]:
        raise ActionError("The cut would remove the whole model. Is the scan the right way up?")
    from . import repair

    kept = None
    if mesh.is_watertight:  # a closed model stays closed: the cut is sealed flat
        try:
            import manifold3d

            solid = manifold3d.Manifold(manifold3d.Mesh(
                vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
                tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
            ))
            if solid.status() == manifold3d.Error.NoError:
                cut = solid.trim_by_plane((0.0, 0.0, 1.0), cut_z).to_mesh()
                kept = trimesh.Trimesh(np.asarray(cut.vert_properties)[:, :3], np.asarray(cut.tri_verts), process=True)
        except Exception as exc:  # noqa: BLE001 - sealing is a bonus; fall back to a plain cut
            log.info("remove_base: could not seal the cut: %r", exc)
    if kept is None or len(kept.faces) == 0:
        from trimesh.intersections import slice_faces_plane

        verts, faces = slice_faces_plane(
            np.asarray(mesh.vertices), np.asarray(mesh.faces), (0.0, 0.0, 1.0), (0.0, 0.0, cut_z)
        )[:2]
        kept = trimesh.Trimesh(verts, faces, process=True)
    if len(kept.faces) == 0:
        raise ActionError("The cut would remove the whole model. Is the scan the right way up?")
    kept = _drop_table_crumbs(repair.tidy(trimesh.Trimesh(kept.vertices, kept.faces, process=False)), cut_z)
    was_open = _open_at(kept, cut_z)
    if was_open:
        # The margin keeps the cut clear of the table, not to make the object shorter.
        kept = repair.flat_lid(kept, cut_z, down=float(margin_mm))
    low = float(mesh.bounds[0][2])
    ending = (
        "The bottom is sealed flat, level with the table." if was_open and not _open_at(kept, cut_z)
        else "The bottom is sealed flat." if not was_open
        else "The bottom is open where the table was: run Clean up or Cut a flat bottom to close it."
    )
    return kept, (
        f"Found the table surface {base_z - low:.1f} mm above the lowest point and cut {float(margin_mm):g} mm above it, "
        f"removing the bottom {cut_z - low:.1f} mm of the scan. {ending}"
    )


def _open_at(mesh, height: float) -> bool:
    """Whether the level cut at ``height`` left an open rim."""
    from . import repair

    edges = repair._open_edges(mesh)
    near = 1e-5 * float(np.linalg.norm(mesh.extents))
    return bool(len(edges)) and bool((np.abs(np.asarray(mesh.vertices)[edges, 2] - height) <= near).all(axis=1).any())


def _drop_table_crumbs(mesh, cut_z: float):
    """Drop the loose flakes a bumpy table leaves just above the cut: separate
    pieces that rise less than 1 mm over it. The object itself always stays."""
    from trimesh.graph import connected_component_labels

    labels = connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    tops = np.full(labels.max() + 1, -np.inf)
    np.maximum.at(tops, labels, mesh.triangles[:, :, 2].max(axis=1))
    keep = tops > cut_z + 1.0
    if keep.all() or not keep.any():
        return mesh
    return mesh.submesh([np.flatnonzero(keep[labels])], append=True, repair=False)


def _table_height(mesh) -> float | None:
    """The height (Z) of the table a scan is standing on, or None.

    The table is the widest flat, level surface near the bottom. Level
    triangles in the bottom quarter are sorted into thin height bands by
    area; the table is the highest band holding at least half the area of
    the biggest one. So a thick turntable is found at its top face, and a
    small flat foot of the object itself, further up, is left alone."""
    z_lo, z_hi = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
    span = z_hi - z_lo
    if span <= 0:
        return None
    centre_z = mesh.triangles_center[:, 2]
    level = (centre_z < z_lo + span * 0.25) & (np.abs(mesh.face_normals[:, 2]) > 0.85)
    if level.sum() < 20:
        return None
    z, area = centre_z[level], mesh.area_faces[level]
    band = max(span * 0.005, 0.2)  # mm: wider than scanner noise on a flat table
    index = np.maximum(0, np.floor((z - z_lo) / band).astype(int))  # an average can round to just below the lowest point
    per_band = np.bincount(index, weights=area)
    # A surface on a band edge falls into two bands: count neighbours together.
    padded = np.pad(per_band, 1)
    joined = padded[:-2] + padded[1:-1] + padded[2:]
    top = int(np.flatnonzero(joined >= joined.max() * 0.5).max())
    near = np.abs(index - top) <= 1
    return float(np.average(z[near], weights=area[near]))


@action(
    "seam_polish",
    "Polish seam after joining",
    "Smooths the rough line left where two broken pieces were put back together. Run it straight after Join a broken piece and only the join is touched; the rest of the model stays exactly as it was.",
    [Param("detail_mm", "number", "How far either side of the join to smooth, in mm. 0.3 suits most prints; use a higher number on large or very rough models.", minimum=0.1, maximum=2.0, default=0.3)],
)
def seam_polish(mesh, detail_mm):
    from scipy.spatial import cKDTree

    from . import repair

    before = len(mesh.faces)
    seam = mesh.metadata.get(SEAM_KEY) if isinstance(mesh.metadata, dict) else None
    if seam is not None and len(seam.get("points", [])):
        # The join is known: smooth a band around it and nothing else.
        reach = float(seam["radius"]) + 4.0 * float(detail_mm)
        distance, _ = cKDTree(np.asarray(seam["points"])).query(np.asarray(mesh.vertices))
        near = distance <= reach
        if near.any():
            result = repair.smooth_near(mesh, near, 10)
            # A polish must not reshape anything: no point may travel
            # further than the detail size.
            shift = np.asarray(result.vertices) - np.asarray(mesh.vertices)
            far = np.linalg.norm(shift, axis=1)
            over = far > float(detail_mm)
            shift[over] *= (float(detail_mm) / far[over])[:, None]
            result.vertices = np.asarray(mesh.vertices) + shift
            share = 100.0 * mesh.area_faces[near[mesh.faces].any(axis=1)].sum() / mesh.area
            moved = float(np.linalg.norm(shift, axis=1).max())
            result.metadata[SEAM_KEY] = seam
            return result, (
                f"Smoothed the join line only: a band {2 * reach:.1f} mm wide, {share:.1f}% of the surface. "
                f"Nothing moved by more than {moved:.2f} mm and the rest of the model is untouched."
            )
    # Where the join is has been lost (another step ran in between, or the
    # model was joined elsewhere), so the whole model is rebuilt instead.
    cleaned = repair.tidy(mesh)
    result, note = repair.make_solid(cleaned, float(detail_mm))
    return result, (
        "MeshRight only remembers where the join is straight after Join a broken piece, so it could not polish the seam alone. "
        f"It rebuilt the whole model as one solid at {float(detail_mm):g} mm detail instead "
        f"({len(result.faces):,} triangles, was {before:,}); {note.split(';', 1)[-1].strip()}"
    )


@action(
    "fill_curved",
    "Fill holes",
    "Fills in holes so the patch follows the shape of the surface around it. A hole in a rounded part gets a rounded patch, not a flat lid. Set a width limit to fill only the small holes and leave bigger openings alone.",
    [
        Param("max_hole_edges", "number", "The largest hole to fill, counted in edge segments around its rim. Higher fills bigger holes too. Leave very large openings unfilled if they are meant to be there.", minimum=10, maximum=1000, default=300),
        Param("max_hole_mm", "number", "Only fill holes up to this many mm across. Wider holes are left open. 0 means no width limit.", minimum=0, maximum=10000, default=0.0),
        Param("keep_round", "boolean", "Leave holes with a round rim open. Drilled and moulded holes are round; tears and missed patches are not. Turn this on for parts with screw holes or bores.", default=False),
    ],
)
def fill_curved(mesh, max_hole_edges, max_hole_mm=0.0, keep_round=False):
    from . import repair

    points = np.asarray(mesh.vertices)
    wide = 0
    round_ones = 0
    torn = 0

    def wanted(ring):
        nonlocal wide, round_ones, torn
        rim = points[np.asarray(ring)]
        if max_hole_mm > 0 and repair.hole_width(rim) > max_hole_mm:
            wide += 1
            return False
        if keep_round and repair.is_round_hole(rim):
            round_ones += 1
            return False
        torn += bool(repair.is_ragged_hole(rim))
        return True

    result, note = repair.fill_holes_curved(mesh, max_edges=int(max_hole_edges), choose=wanted)
    why = []
    if wide:
        why.append(f"{wide} wider than {max_hole_mm:g} mm")
    if round_ones:
        why.append(f"{round_ones} round")
    if note == "No holes were picked to fill.":
        if round_ones and not wide:
            return result, f"Every hole is round ({round_ones}), so nothing was filled. Untick \"Leave round holes open\" to fill them too."
        if round_ones:
            return result, f"Nothing was filled: {' and '.join(why)}."
        return result, f"No hole is {max_hole_mm:g} mm across or less, so nothing was filled. Raise the width limit to fill bigger holes."
    if why:
        note += f" ({', '.join(why)})"
    if torn:
        note = note.rstrip(".") + f". {torn} had a torn rim, so {'its patch' if torn == 1 else 'their patches'} may show a crease: if so, press Undo and use Repair a wound, which smooths the rim first."
    return result, note


@action(
    "fill_picked",
    "Fill picked holes",
    "Fills the holes you picked with patches that carry on the surface around them. Every other opening stays exactly as it is.",
    [Param("points", "points", "One spot on the rim of each hole to fill.", minimum=1, maximum=20000)],
)
def fill_picked(mesh, points):
    from dataclasses import replace

    from . import repair

    holes, rims = repair.hole_rims(mesh)
    if not holes:
        raise ActionError("There are no holes in this model.")
    from scipy.spatial import cKDTree

    corners = np.concatenate([np.unique(r) for r in rims])
    owner = np.repeat(np.arange(len(holes)), [len(np.unique(r)) for r in rims])
    far, nearest = cKDTree(np.asarray(mesh.vertices)[corners]).query(points)
    if float(np.max(far)) > 0.01 * float(np.linalg.norm(mesh.extents)):
        raise ActionError("One of those spots is not on the rim of a hole. The model may have changed: open Fill holes again.")
    picked = set(owner[nearest].tolist())
    chosen = [replace(h, fill=i in picked) for i, h in enumerate(holes)]
    result = repair.fill_holes(mesh, chosen)
    closed = [h for h in chosen if h.fill]
    missed = len(repair._hole_info(result)) - (len(holes) - len(closed))
    if missed >= len(closed):
        raise ActionError("Those holes could not be filled on their own. Try Make it printable, or fill all of them at once.")
    if missed > 0:
        return result, f"Filled {len(closed) - missed} of the {len(closed)} holes you picked; the other {missed} could not be closed"
    note = f"Filled {len(closed)} hole{'s' if len(closed) != 1 else ''} (widest {plain(max(h.across_mm for h in closed), 3)} mm)"
    left = len(holes) - len(closed)
    return result, note + (f"; left {left} open" if left else "")


@action(
    "remove_spikes",
    "Remove spikes",
    "Presses down the sharp needles and pimples a scanner leaves where it misread the surface. Only each spike and the points touching it move. The rest of the model, and the real corners and edges of a part, stay exactly where they are.",
    [Param("strength", "choice", "How small a spike to go after: gentle takes only the tall needles, standard also takes shorter ones.", choices=("gentle", "standard"), default="standard")],
)
def remove_spikes(mesh, strength):
    from . import repair

    heights = {"gentle": 2.5, "standard": 1.5}[strength]
    result, count = repair.remove_spikes(mesh, heights)
    if not count:
        return mesh, "No spikes found. For an all-over grainy surface use Smooth scan."
    base = repair.join_corners(mesh)
    note = f"Pressed down {count} spike{'s' if count != 1 else ''}."
    if len(base.vertices) == len(result.vertices):
        moved = int((np.abs(np.asarray(base.vertices) - np.asarray(result.vertices)).max(axis=1) > 1e-9).sum())
        note += f" {moved:,} of {len(base.vertices):,} points moved; the rest are exactly where they were."
    return result, note


@action(
    "repair_wound",
    "Repair wound (missing piece)",
    "For when the broken piece is gone and you are left with a ragged open hole. Smooths the jagged rim of the hole, leaves the rest of the model alone, and fills the hole following the shape of the surface around it.",
    [
        Param("smooth_passes", "number",
              "How much to smooth the ragged rim before filling. More gives a softer join; less keeps a sharper edge. 5 to 15 suits most breaks.",
              minimum=0, maximum=50, default=8),
        Param("max_hole_edges", "number",
              "The largest wound to fill, counted in edge segments around its rim. Raise this if the hole is not being filled.",
              minimum=10, maximum=2000, default=600),
    ],
)
def repair_wound(mesh, smooth_passes, max_hole_edges):
    from . import repair

    working = repair.join_corners(mesh)  # split corners would tear apart when smoothed
    loops = repair.boundary_loops(working)
    if not loops:
        return working, "No open hole was found, so there is no wound to repair."
    wounds = [lp for lp in loops if len(lp) <= int(max_hole_edges)]
    touched = 0.0
    if wounds and int(smooth_passes) > 0:
        # Only the rim of each wound and the few rows of triangles next to it.
        rim = np.zeros(len(working.vertices), dtype=bool)
        rim[np.concatenate([np.asarray(lp) for lp in wounds])] = True
        band = repair.grow(working, rim, WOUND_RINGS)
        working = repair.smooth_near(working, band, int(smooth_passes))
        touched = 100.0 * working.area_faces[band[working.faces].any(axis=1)].sum() / working.area

    result, fill_note = repair.fill_holes_curved(working, max_edges=int(max_hole_edges))
    left = len(repair.boundary_loops(result))
    closed = max(0, len(loops) - left)
    if not wounds:
        return working, fill_note
    note = (
        f"Smoothed the ragged rim of {len(wounds)} hole{'s' if len(wounds) != 1 else ''} "
        f"({touched:.1f}% of the surface, the rest was not moved) and filled {closed} of {len(loops)}. "
    ) if int(smooth_passes) > 0 else f"Filled {closed} of {len(loops)} hole{'s' if len(loops) != 1 else ''} without smoothing. "
    note += (
        "The model is now fully closed." if result.is_watertight
        else "Some gaps are still open: try Make solid to close them."
    )
    return result, note


def _load_reference(scan_id: str) -> trimesh.Trimesh:
    """Look up a reference mesh by its scan_id from the pending scan store."""
    from . import merge

    entry = merge.PENDING.get(scan_id)
    if entry is None:
        raise ActionError("That reference file is no longer open. Please upload it again via Add scan.")
    return entry[1]


@action(
    "deviation_map",
    "Show repair accuracy",
    "Colours the model to show exactly what changed after a repair. Add the original file first, then run this. Green matches the original within 0.5 mm, yellow moved slightly, red moved the most.",
    [Param("reference", "text", "The id of the original file you added to compare against.", maximum=64)],
)
def deviation_map(mesh, reference):
    from . import repair

    ref_mesh = _load_reference(reference)
    distances = repair.surface_deviation(mesh, ref_mesh)
    # Colour scale: 0 mm = green, 0.5–2 mm = yellow→orange, >2 mm = red
    greens = np.array([0.2, 0.8, 0.3])
    yellows = np.array([1.0, 0.85, 0.1])
    reds = np.array([0.9, 0.1, 0.1])
    rgb = np.where(
        distances[:, None] < 0.5,
        greens + (yellows - greens) * (distances / 0.5)[:, None],
        yellows + (reds - yellows) * np.clip((distances - 0.5) / 1.5, 0, 1)[:, None],
    )
    rgb = np.clip(rgb, 0, 1)
    from . import colour

    result = colour.paint_map(mesh, (rgb * 255).astype(np.uint8))
    p50 = float(np.percentile(distances, 50))
    p95 = float(np.percentile(distances, 95))
    worst = float(distances.max())
    return result, (
        f"Repair accuracy: half of the surface is within {p50:.2f} mm of the original, "
        f"95% is within {p95:.2f} mm, and the furthest point is {worst:.2f} mm away. "
        "Green is accurate, yellow is 0.5 to 2 mm out, red is over 2 mm."
    )


@action(
    "scan_to_print",
    "Scan to print",
    "One button that does the full clean-up chain: removes the scan table, smooths the surface, cuts the triangle count down to a printable size, and closes the model so it is ready to print. Use this on a raw scanner export straight off the device.",
    [Param("target_triangles", "number", "How many triangles to keep. 100,000 is right for most prints; raise it to keep more surface detail.", minimum=10000, maximum=500000, default=100000)],
)
def scan_to_print(mesh, target_triangles):
    from . import repair

    steps = []
    started = len(mesh.faces)
    # Weld split corners first: smoothing a mesh whose triangles do not share
    # corners pulls each triangle apart and leaves gaps everywhere.
    result = repair.join_corners(mesh)

    # Step 1: remove the scan table if there is one
    if result.extents[2] >= 2 and _table_height(result) is not None:
        try:
            result, _ = run_action(result, "remove_base", {"margin_mm": 0.5})
            steps.append("removed the scan table")
        except ActionError:
            pass  # no safe cut: carry on with the table left in

    # Step 2: smooth scan noise
    import trimesh.smoothing as sm
    sm.filter_taubin(result, lamb=0.5, nu=0.53, iterations=8)
    steps.append("smoothed the surface")

    # Step 3: reduce detail
    target = int(target_triangles)
    if len(result.faces) > target:
        result = repair.reduce_detail(result, target)

    # Step 4: clean up
    result = repair.tidy(result)
    steps.append("cleaned up")

    # Step 5: close the model if it is still open
    if not result.is_watertight:
        result, _ = repair.make_solid(result, 0.0)
        steps.append("closed it into one solid")
        # Closing rebuilds the surface with its own triangle count, so the
        # target is applied again.
        if len(result.faces) > target:
            result = repair.tidy(repair.reduce_detail(result, target))

    steps.append(f"{started:,} triangles became {len(result.faces):,}")
    ending = "The model is closed and ready to check." if result.is_watertight else "The model still has open edges: run Clean up or Make solid."
    return result, "Scan to print: " + ", ".join(steps) + ". " + ending


@action(
    "curvature_map",
    "Curvature map",
    "Colours the model by its shape: orange on bumps and rounded edges, blue in dips and concave areas, grey on flat surfaces. Useful for spotting dents, bumps and scanner artefacts that the eye misses.",
    [],
)
def curvature_map(mesh):
    from . import repair

    kappa = repair.mean_curvature(mesh)
    # Normalise: map negative (concave) to blue, zero to grey, positive (convex) to orange/red.
    # Use a symmetric range around 0 based on the 95th percentile of |kappa|.
    p95 = float(np.percentile(np.abs(kappa), 95)) or 1e-6
    t = np.clip(kappa / p95, -1.0, 1.0)  # -1=concave, 0=flat, +1=convex
    grey = np.array([0.55, 0.55, 0.55])
    warm = np.array([0.95, 0.45, 0.1])   # convex = orange
    cool = np.array([0.1, 0.45, 0.85])   # concave = blue
    rgb = np.where(
        t[:, None] >= 0,
        grey + (warm - grey) * t[:, None],
        grey + (cool - grey) * (-t[:, None]),
    )
    rgb = np.clip(rgb, 0, 1)
    from . import colour

    result = colour.paint_map(mesh, (rgb * 255).astype(np.uint8))
    flat_pct = int((np.abs(kappa) < p95 * 0.15).sum() * 100 / len(kappa))
    return result, (
        f"Curvature map: {flat_pct}% of the surface is flat (grey). "
        "Bumps and rounded edges are orange, dents and hollows are blue."
    )


@action(
    "symmetry_repair",
    "Symmetry repair",
    "For a part that should be the same on both sides but has one side missing or damaged. MeshRight finds the mirror line, takes the good side, and rebuilds the damaged side as its reflection.",
    [Param("keep", "text", "Which side to use as the template: auto = MeshRight picks the less-damaged side, positive or negative = you choose.",
           default="auto")],
)
def symmetry_repair_action(mesh, keep):
    if keep not in ("auto", "positive", "negative"):
        raise ActionError("'keep' must be 'auto', 'positive', or 'negative'.")
    from .symmetry import SymmetryError
    from .symmetry import symmetry_repair as _sym_repair
    try:
        return _sym_repair(mesh, keep=keep)
    except SymmetryError as e:
        raise ActionError(str(e)) from e


@action(
    "photo_repair",
    "Photo-guided repair",
    "Take a photo of the intact version of your broken part and click at least 4 matching spots on the photo and on the scan. MeshRight works out where the camera was, fills only the holes the photo shows as solid, and keeps each patch inside the outline of the part in the photo.",
    [
        Param("photo_data", "text",
              "The photo of the original part, encoded as base64 (JPEG or PNG, up to about 30 MB).", maximum=PHOTO_MAX_CHARS),
        Param("pts2d", "text",
              "Matching spots on the photo as pixel positions separated by commas: x1,y1,x2,y2,x3,y3,x4,y4 (at least 4 pairs; 6 or more is more accurate).", maximum=512),
        Param("pts3d", "text",
              "The same spots on the 3D model, in the same order, as coordinates separated by commas: x1,y1,z1,x2,y2,z2,... (at least 4 sets).", maximum=512),
        Param("bg_threshold", "number",
              "How different the object needs to be from the background for MeshRight to tell them apart. Lower picks up more; raise it if the background bleeds into the object.",
              minimum=5, maximum=100, default=30),
    ],
)
def photo_repair(mesh, photo_data, pts2d, pts3d, bg_threshold):
    import base64
    import io

    from PIL import Image as PilImage

    from . import repair
    from .photo import extract_object_mask, fit_camera, project_vertices

    try:
        img_bytes = base64.b64decode(photo_data)
    except Exception as e:
        raise ActionError("The photo could not be read. Choose a JPEG or PNG file.") from e
    try:
        from PIL import ImageOps

        image = PilImage.open(io.BytesIO(img_bytes))
        image = ImageOps.exif_transpose(image)  # a phone stores a portrait photo sideways
        img_w, img_h = image.size
        if img_w * img_h > PHOTO_MAX_PIXELS:
            raise ActionError(
                f"The photo is {img_w * img_h / 1e6:.0f} megapixels, which is more than MeshRight can work with "
                f"({PHOTO_MAX_PIXELS // 1_000_000}). Save a smaller copy and try again."
            )
    except ActionError:
        raise
    except Exception as e:
        raise ActionError("The photo could not be opened. Make sure it is a JPEG or PNG file.") from e

    def _parse_floats(s: str, cols: int, what: str) -> np.ndarray:
        try:
            vals = [float(x.strip()) for x in s.split(",") if x.strip()]
        except ValueError as e:
            raise ActionError(f"The spots {what} could not be read. They should be numbers separated by commas.") from e
        if len(vals) % cols != 0 or len(vals) < cols * 4:
            raise ActionError(f"At least 4 matching spots are needed {what}.")
        return np.array(vals, dtype=np.float64).reshape(-1, cols)

    p2d = _parse_floats(pts2d, 2, "on the photo")
    p3d = _parse_floats(pts3d, 3, "on the model")
    if len(p2d) != len(p3d):
        raise ActionError(f"There are {len(p2d)} spots on the photo but {len(p3d)} on the model. Each spot needs its match.")

    try:
        P, miss = fit_camera(p2d, p3d, img_w, img_h)
    except Exception as e:
        raise ActionError("MeshRight could not work out where the camera was. Click the matching spots again, spread wide across the part.") from e
    # The clicked spots must land where they were clicked, or nothing else can be trusted.
    if miss > PHOTO_MAX_MISS * max(img_w, img_h):
        raise ActionError(
            f"The spots on the photo and on the model do not line up (they miss by about {miss:.0f} pixels). "
            "Click them again, in the same order on both, spread wide across the part."
        )

    try:
        photo_mask = extract_object_mask(image, threshold=int(bg_threshold))
    except Exception as e:
        raise ActionError("MeshRight could not pick the part out from the background of the photo. A plain background works best.") from e

    verts = np.asarray(mesh.vertices, dtype=np.float64)

    def in_outline(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each point: is it inside the picture, and inside the part's outline."""
        px = project_vertices(points, P)
        seen = (px[:, 0] >= 0) & (px[:, 0] < img_w) & (px[:, 1] >= 0) & (px[:, 1] < img_h)
        solid = np.zeros(len(points), dtype=bool)
        at = px[seen].astype(int)
        solid[seen] = photo_mask[at[:, 1], at[:, 0]]
        return seen, solid

    seen_all, solid_all = in_outline(verts)
    if seen_all.mean() < 0.5 or solid_all[seen_all].mean() < 0.5:
        raise ActionError(
            "With those spots the model does not sit over the part in the photo. "
            "Click the matching spots again, or raise or lower the background setting if the outline of the part was not found."
        )

    loops = repair.boundary_loops(mesh)
    if not loops:
        return mesh, "The model has no open holes, so there is nothing for the photo to guide."

    def photo_shows_solid(ring) -> bool:
        ring = np.asarray(ring)
        seen, solid = in_outline(verts[ring])
        return bool(seen.mean() > 0.5 and solid[seen].mean() > 0.5)

    wanted = [lp for lp in loops if len(lp) <= PHOTO_MAX_HOLE and photo_shows_solid(lp)]
    if not wanted:
        return mesh, (
            f"The photo does not show any of the {len(loops)} open hole{'s' if len(loops) != 1 else ''} as solid, so nothing was filled. "
            "If a hole should have been filled, take the photo from the side the hole is on."
        )
    wanted_keys = {frozenset(lp) for lp in wanted}
    pulled = {"n": 0}

    def keep_inside(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
        """Pull any patch point that pokes outside the part's outline in the
        photo back towards the middle of its hole until it is inside."""
        points = points.copy()
        moved = np.zeros(len(points), dtype=bool)
        for _ in range(12):
            seen, solid = in_outline(points)
            out = seen & ~solid
            if not out.any():
                break
            points[out] += 0.3 * (centres[out] - points[out])
            moved |= out
        pulled["n"] = int(moved.sum())
        return points

    result, _ = repair.fill_holes_curved(
        mesh, max_edges=PHOTO_MAX_HOLE, choose=lambda ring: frozenset(ring) in wanted_keys, shape=keep_inside
    )
    left = len(loops) - len(wanted)
    note = (
        f"Lined the photo up with the model (the clicked spots match to about {miss:.0f} pixels). "
        f"Filled {len(wanted)} hole{'s' if len(wanted) != 1 else ''} that the photo shows as solid"
    )
    note += f" and left {left} alone." if left else "."
    if pulled["n"]:
        note += f" {pulled['n']} patch points were pulled back inside the outline of the part in the photo."
    else:
        note += " Every patch already sat inside the outline of the part in the photo."
    return result, note


# ---------------------------------------------------------------- mold making


@action(
    "analyse_mold",
    "Check if a mold can be made",
    "Before making a mold, check whether this part will cast cleanly. "
    "MeshRight looks at the shape and tells you how many mold pieces it needs, "
    "whether any tiny details will be lost, and whether the cast part will pop out easily. "
    "Simple shapes get a one-click result. Complex shapes show a checklist you can adjust.",
    [
        Param("nozzle_mm", "number",
              "Your printer's nozzle width in mm. Details finer than this will blur in the mold cavity.",
              minimum=0.1, maximum=1.2, default=0.4),
        Param("min_wall_mm", "number",
              "Thinnest wall the mold should have, in mm. Thinner than this and the mold may crack.",
              minimum=1.0, maximum=5.0, default=1.5),
    ],
)
def analyse_mold_action(mesh, nozzle_mm, min_wall_mm):
    from .mold import analyse
    a = analyse(mesh, nozzle_mm=float(nozzle_mm), min_wall_mm=float(min_wall_mm))

    lines = []
    if a.is_simple:
        lines.append(f"Ready to cast in a {a.n_parts}-piece mold. No issues found.")
    else:
        lines.append(f"This part needs a {a.n_parts}-piece mold, with these points to check:")
        for issue in a.issues:
            fix = "Fix recommended" if issue.default_fix else "Optional fix"
            lines.append(f"[{fix}] {issue.message} {issue.detail}")

    way = ["left and right", "front and back", "up and down"][int(np.argmax(np.abs(a.split_axis)))]
    lines.append(
        f"Suggested settings: mold walls {a.wall_mm:.1f} mm thick, a {a.clearance_mm:.1f} mm gap "
        f"between the halves, and the halves pulling apart {way}."
    )
    return mesh, "\n".join(lines)


@action(
    "make_mold",
    "Make a casting mold",
    "Builds a split mold around your part so you can cast copies in silicone or resin. "
    "The result is two (or more) mold halves, ready to print, with a hole to pour the casting "
    "material in, small channels so air can escape, alignment pins so the halves line up, "
    "and bolt holes around the edge for clamping. "
    "Run 'Check if a mold can be made' first to see if anything needs adjusting. "
    "Simple shapes work with one click.",
    [
        Param("wall_mm", "number",
              "How thick the mold walls are in mm. Thicker = stronger mold, uses more filament. "
              "0 = MeshRight chooses automatically based on the part size.",
              minimum=0, maximum=30, default=0),
        Param("clearance_mm", "number",
              "Tiny gap between the mold cavity and the part, in mm. "
              "Smaller = more accurate cast. Larger = easier to remove the cast part. "
              "0.2 mm suits most materials.",
              minimum=0.0, maximum=1.0, default=0.2),
        Param("smooth_fine_details", "boolean",
              "Smooth away details smaller than the nozzle before building the mold. "
              "Gives a cleaner cavity surface. Turn off only if you need every tiny detail captured.",
              default=True),
        Param("include_clamps", "boolean",
              "Also build a printable C-clamp that holds the two mold halves together while the "
              "material sets. Print two copies, one for each end of the mold.",
              default=True),
        Param("nozzle_mm", "number",
              "Your printer nozzle width in mm, used to detect details that won't print in the cavity.",
              minimum=0.1, maximum=1.2, default=0.4),
    ],
)
def make_mold_action(mesh, wall_mm, clearance_mm, smooth_fine_details, include_clamps, nozzle_mm):
    from .mold import MoldError, analyse, build

    try:
        a = analyse(mesh, nozzle_mm=float(nozzle_mm))
    except Exception as e:
        raise ActionError(f"Could not analyse part for mold making: {e}") from e

    skipped: list[str] = []  # features that could not be cut, for the receipt
    try:
        parts = build(
            mesh, a,
            smooth=bool(smooth_fine_details),
            add_clamps=bool(include_clamps),
            clearance_mm=float(clearance_mm),
            wall_mm=float(wall_mm) if float(wall_mm) > 0 else None,
            notes=skipped,
        )
    except MoldError as e:
        raise ActionError(str(e)) from e

    top = parts["top"]
    gap = 10.0
    is_three_part = "side_a" in parts

    if is_three_part:
        side_a = parts["side_a"]
        side_b = parts["side_b"]
        top_w = float(top.bounding_box.extents[0])
        sa_w = float(side_a.bounding_box.extents[0])
        sb_w = float(side_b.bounding_box.extents[0])
        top.apply_translation([-sa_w / 2 - top_w / 2 - gap, 0, 0])
        side_b.apply_translation([sb_w / 2 + sa_w / 2 + gap, 0, 0])
        combined_parts = [top, side_a, side_b]
    else:
        bot = parts["bottom"]
        top_w = float(top.bounding_box.extents[0])
        bot_w = float(bot.bounding_box.extents[0])
        top.apply_translation([-top_w / 2 - gap / 2, 0, 0])
        bot.apply_translation([bot_w / 2 + gap / 2, 0, 0])
        combined_parts = [top, bot]

    clamp_note = ""
    if "clamp" in parts:
        clamp = parts["clamp"]
        cur_max = max(p.bounding_box.bounds[1][0] for p in combined_parts)
        clamp_w = float(clamp.bounding_box.extents[0])
        clamp.apply_translation([cur_max + gap + clamp_w / 2, 0, 0])
        combined_parts.append(clamp)
        clamp_note = " Clamp shown on the right. Print two copies."

    combined = trimesh.util.concatenate(combined_parts)

    piece_desc = "3-piece (top + two side pieces)" if is_three_part else "2-piece"
    features = "alignment pins, pour hole and air vents" if not skipped else "some features left out (see below)"
    note_lines = [
        f"Mold built: {piece_desc} mold with {features}.",
    ]
    if is_three_part:
        note_lines.append(
            "  This part has undercuts. The bottom is split into two side pieces that pull out sideways."
        )
    for text in skipped:
        note_lines.append(f"  Left out: {text}")
    for issue in a.issues:
        if issue.default_fix:
            note_lines.append(f"  Fixed automatically: {issue.message}")
        else:
            note_lines.append(f"  Note: {issue.message}")
    note_lines.append(
        f"Wall thickness: {a.wall_mm:.1f} mm. Cavity clearance: {clearance_mm} mm. "
        f"To save each piece separately, use Erase piece then export."
        + clamp_note
    )
    return combined, "\n".join(note_lines)


# ---------------------------------------------------------------- remesh


def _same_body(before: trimesh.Trimesh, after: trimesh.Trimesh) -> bool:
    """Whether a new set of triangles still has the same size and material."""
    if np.abs(after.bounds - before.bounds).max() > 0.03 * float(np.linalg.norm(before.extents)):
        return False
    if not before.is_watertight or not after.is_watertight:
        return True
    return abs(abs(float(after.volume)) / max(abs(float(before.volume)), 1e-12) - 1) < 0.1


def _closed_again(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Mend the few spots where a new set of triangles did not meet."""
    from dataclasses import replace

    from . import repair

    mesh = repair.heal_small_faults(mesh)
    if not mesh.is_watertight:
        mesh = repair.fill_holes(mesh, [replace(h, fill=True, reason="") for h in repair._hole_info(mesh)])
    return mesh


def _can_be_merged(vertices: np.ndarray, faces: np.ndarray) -> bool:
    """Try a small part first. On a tangled surface hardly any triangles can be
    merged, and the whole of it would then take hours to get nowhere."""
    import fast_simplification

    height = vertices[faces[:, 0], 0]
    part = faces[np.argsort(height)[len(faces) // 2 - 20_000:len(faces) // 2 + 20_000]]
    used, part = np.unique(part, return_inverse=True)
    left = fast_simplification.simplify(vertices[used], part.reshape(-1, 3), target_reduction=0.5)[1]
    return len(left) < 0.7 * 40_000


@action(
    "remesh",
    "Even out triangles",
    "Rebuilds the triangle layout so all triangles are roughly the same size. Useful after scanning (where triangles can be tiny in some spots and huge in others), before printing detailed surfaces, or before sculpting. The shape stays the same; only the triangle pattern changes. The message afterwards says how even the triangles were before and after.",
    [
        Param(
            "target_triangles",
            "number",
            "How many triangles to aim for in the result. 50,000 is a good starting point for most prints. Raise it to keep more detail.",
            minimum=5000,
            maximum=500000,
            default=50000,
        ),
        Param(
            "smooth",
            "boolean",
            "Apply a light smoothing pass after remeshing to reduce any tiny bumps introduced by the triangle layout change.",
            default=True,
        ),
    ],
)
def remesh(mesh, target_triangles, smooth):
    import fast_simplification as _fs
    import trimesh.smoothing as _ts

    from . import repair

    orig_count = len(mesh.faces)
    target = max(1000, int(target_triangles))
    spread_before = repair.edge_spread(mesh)

    # First choice: rebuild from evenly spread points. On walls thinner than
    # the new triangles that can leave gaps, so a closed model that comes
    # back open is redone the plainer way below.
    result, plain = None, False
    try:
        # Thin walls need finer triangles than were asked for: try up to four times as many.
        for tries in (target, 2 * target, 4 * target):
            if tries > max(target, 200_000):
                break
            even = repair.even_triangles(mesh, tries)
            if mesh.is_watertight and not even.is_watertight:
                even = _closed_again(even)
            if len(even.faces) and not (mesh.is_watertight and not even.is_watertight) and _same_body(mesh, even):
                result = even
                break
    except Exception as exc:  # noqa: BLE001 - the plainer way still works
        log.info("remesh: even rebuild failed: %r", exc)
    if result is None:
        plain = True
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        # Split every long edge, then merge small triangles down to the target.
        target_edge = float(np.sqrt(mesh.area / target) * 1.4)
        try:
            out_v, out_f = split_long_edges(verts, faces, target_edge, most=2_000_000)
        except TooFine:
            raise ActionError("This model is too large and thin for that many triangles. Try a smaller number.") from None
        if len(out_f) > max(400_000, 1.5 * target) and not _can_be_merged(out_v, out_f):
            raise ActionError("This surface is too tangled to even out at that number of triangles. "
                              "Press Make it printable first, or try a smaller number. Nothing was changed.")
        for _ in range(6):  # fast_simplification removes at most about 60% in one go
            current = len(out_f)
            if current <= target * 1.05:
                break
            reduction = min(0.92, 1.0 - target / current)
            if reduction < 0.02:
                break
            prev = current
            out_v, out_f = _fs.simplify(out_v, out_f, target_reduction=float(reduction))
            if len(out_f) >= prev * 0.97:
                break  # no longer getting anywhere
        result = trimesh.Trimesh(out_v, out_f, process=False)
        if not _same_body(mesh, result) or (mesh.is_watertight and not result.is_watertight):
            raise ActionError("This model is too thin for that many triangles, and the walls would run together. "
                              "Try a bigger number. Nothing was changed.")

    if smooth:
        smoothed = _ts.filter_taubin(result.copy(), lamb=0.5, nu=0.53, iterations=5)
        if _same_body(mesh, smoothed):
            result = smoothed

    after_count = len(result.faces)
    spread_after = repair.edge_spread(result)
    if spread_after < spread_before * 0.95:
        evenness = f"The triangles are more even: the long edges were {spread_before:.1f} times the short ones and are now {spread_after:.1f} times."
    elif spread_after > spread_before * 1.05:
        evenness = f"The triangles did not come out more even (long edges {spread_after:.1f} times the short ones, was {spread_before:.1f}), so undo this if evenness was the aim."
    else:
        evenness = f"The triangles were already about as even as this step makes them (long edges {spread_after:.1f} times the short ones)."
    change = repair.describe_change(repair.surface_change(mesh, result))
    if plain:
        evenness += " This model has walls too thin for the even rebuild at this triangle count, so a plainer method was used: raise the triangle count for a more even result."
    return result, (
        f"Rebuilt the triangles: {orig_count:,} became {after_count:,} (aiming for {target:,}). {evenness} "
        + ("Light smoothing applied; " if smooth else "No smoothing; ") + change
    )



# ---------------------------------------------------------------- cutting

PIN_PARAMS = [
    Param("pins", "boolean", "Add alignment pins so the parts line up perfectly when glued.", default=True),
    Param("pin_mm", "number", "How thick the pins are, in mm. Thicker pins are stronger.", minimum=1.5, maximum=20, default=4.0),
    Param("numbers", "boolean", "Engrave a number on each cut face so you know which part goes where.", default=True),
    Param("clearance_mm", "number", "How much wiggle room each pin has in its hole, in mm. 0.3 suits most printers. Raise it if the parts are stiff to push together, lower it if they wobble.", minimum=0.1, maximum=0.6, default=0.3),
]


@action(
    "cut_in_two",
    "Cut in two",
    "Cuts the model in half along a flat plane, seals both sides, and adds alignment pins so the halves line up when you glue them back.",
    [AXIS, Param("position_mm", "number", "Where along that axis to make the cut, in mm."), *PIN_PARAMS],
)
def cut_in_two(mesh, axis, position_mm, pins, pin_mm, numbers, clearance_mm):
    from . import cut

    try:
        return cut.cut_in_two(mesh, axis, position_mm, pins, pin_mm, numbers, clearance_mm)
    except cut.CutError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "split_to_fit",
    "Split to fit the printer",
    "Cuts a model that is too big for the printer into smaller parts that each fit the bed, with alignment pins so they glue back together in the right order.",
    [
        Param("bed_x", "number", "Your printer's bed width, in mm.", minimum=10, maximum=5000),
        Param("bed_y", "number", "Your printer's bed depth, in mm.", minimum=10, maximum=5000),
        Param("bed_z", "number", "Your printer's maximum print height, in mm.", minimum=10, maximum=5000),
        *PIN_PARAMS,
    ],
)
def split_to_fit(mesh, bed_x, bed_y, bed_z, pins, pin_mm, numbers, clearance_mm):
    from . import cut

    try:
        return cut.split_to_fit(mesh, (bed_x, bed_y, bed_z), pins, pin_mm, numbers, clearance_mm)
    except cut.CutError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "add_hole",
    "Add a hole",
    "Drills a round hole into the surface, for a screw, magnet, cable or any other insert.",
    [
        Param("point", "numbers", "Where to drill: click on the surface where you want the hole.", minimum=3, maximum=3),
        Param("direction", "numbers", "Which way the hole goes into the model (set automatically when you click).", minimum=3, maximum=3),
        Param("diameter_mm", "number", "How wide the hole is, in mm. 3.2 mm fits an M3 screw.", minimum=0.5, maximum=200, default=3.2),
        Param("depth_mm", "number", "How deep the hole is, in mm. Set to 0 to go all the way through.", minimum=0, maximum=5000, default=0.0),
    ],
)
def add_hole(mesh, point, direction, diameter_mm, depth_mm):
    import manifold3d

    from .cut import CutError, _affine, _to_manifold, _to_mesh

    length = float(np.linalg.norm(direction))
    if length == 0:
        raise ActionError("The hole needs a direction.")
    direction = direction / length
    try:
        solid = _to_manifold(mesh)
    except CutError as exc:
        raise ActionError(str(exc)) from exc
    through = depth_mm <= 0
    depth = float(np.linalg.norm(mesh.extents)) * 2 if through else depth_mm
    lead = 0.5 + diameter_mm * 0.05  # start just outside the surface
    cylinder = manifold3d.Manifold.cylinder(depth + lead, diameter_mm / 2, diameter_mm / 2, 48, False)
    turn = trimesh.geometry.align_vectors([0, 0, 1], direction)[:3, :3]
    start = np.asarray(point) - direction * lead
    drilled = solid - cylinder.transform(_affine(turn, start))
    result = _to_mesh(drilled)
    if abs(result.volume - mesh.volume) < 1e-9 * max(mesh.volume, 1):
        raise ActionError("The hole missed the model. Click on the model's surface.")
    what = "all the way through" if through else f"{depth_mm:g} mm deep"
    return result, f"Added a {diameter_mm:g} mm hole, {what}"


@action(
    "extend_break",
    "Rebuild a broken end",
    "Rebuilds a snapped-off tab, ear or lug by growing it forward from the flat break surface, following the curve and taper it had before it broke. Clicking next to an open edge continues the surface from that edge instead.",
    [
        Param("point", "numbers", "Click on the flat break surface where the piece snapped off, or next to the open edge to continue.", minimum=3, maximum=3),
        Param("length_mm", "number", "How long the rebuilt end should be, in mm.", minimum=0.5, maximum=1000, default=10.0),
        Param("follow_curve", "boolean", "Follow the bend the part had before it broke, rather than growing straight.", default=True),
        Param("taper", "boolean", "Follow the way the part was getting narrower or wider before the break.", default=True),
    ],
)
def extend_break(mesh, point, length_mm, follow_curve, taper):
    from . import extend

    try:
        return extend.extend_break(mesh, point, length_mm, follow_curve, taper)
    except extend.ExtendError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "hollow",
    "Hollow for resin",
    "Makes the inside of the model hollow so resin printers use less resin. Adds drain holes at the bottom so liquid resin can pour out after printing. Not needed for filament printers: the slicer handles that.",
    [
        Param("wall_mm", "number", "How thick the outer shell should be, in mm. Thicker = stronger but uses more resin.", minimum=0.8, maximum=20, default=2.0),
        Param("drain_holes", "boolean", "Add holes at the bottom so liquid resin can drain out after printing.", default=True),
        Param("hole_mm", "number", "How wide the drain holes are, in mm.", minimum=1, maximum=30, default=3.0),
    ],
)
def hollow(mesh, wall_mm, drain_holes, hole_mm):
    from . import repair

    try:
        return repair.hollow(mesh, wall_mm, drain_holes, hole_mm)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc


# ---------------------------------------------------------------- getting ready for CAD


@action(
    "prepare_for_cad",
    "Prepare for CAD",
    "Gets the model ready to open in a CAD program such as FreeCAD. "
    "It cuts the triangle count down to what a CAD program can convert, stands the model square "
    "on its flat faces, sits it on zero and puts the origin under its middle. "
    "Export it afterwards as STL, OBJ or 3MF and bring it into your CAD program as a mesh.",
    [Param("triangles", "number",
           "About how many triangles to keep. CAD programs turn every triangle into a face, "
           "so 10,000 keeps them quick. Go higher only if fine detail matters more than speed.",
           minimum=500, maximum=500_000, default=10_000)],
)
def prepare_for_cad(mesh, triangles):
    from . import cad, repair

    result, done = cad.prepare(mesh, int(triangles))
    parts = []
    if done["after"] < done["before"]:
        parts.append(f"Reduced from {done['before']:,} to {done['after']:,} triangles.")
    else:
        parts.append(f"Kept all {done['after']:,} triangles, already light enough.")
    if done["held"]:
        parts.append("It stopped there because going lower would have changed the shape.")
    if done["turned"] > 0.01:
        parts.append(f"Turned it {done['turned']:.1f} degrees so its flat faces line up with the axes.")
    elif done["squared"]:
        parts.append("Its flat faces already line up with the axes.")
    else:
        parts.append("No large flat faces to square it to, so it was left facing the way it was.")
    x, y, z = done["size"]
    parts.append(
        f"It now sits on zero with the origin under its middle. "
        f"Size: {x:.2f} mm left to right, {y:.2f} mm front to back, {z:.2f} mm tall."
    )
    if done["after"] < done["before"]:
        was = mesh.copy()
        was.apply_transform(done["placed"])
        parts.append(repair.describe_change(repair.surface_change(was, result)).capitalize() + ".")
    if not done["closed"]:
        parts.append(
            "The model still has holes, so a CAD program will open it as a hollow skin, not a solid. "
            "Run Make Solid first if you need a solid."
        )
    if done["after"] > 12_000:
        parts.append("The more triangles a model has, the slower a CAD program is at converting it.")
    return result, " ".join(p for p in parts if p)


@action(
    "measure_for_cad",
    "Measure for CAD",
    "Lists the sizes you need to redraw the part in a CAD program: the overall size, "
    "where each flat face sits, and every round hole and shaft with its diameter and centre. "
    "Nothing is changed. For exact figures run Prepare for CAD first, so the part stands square.",
    [],
)
def measure_for_cad(mesh):
    from . import cad

    try:
        return mesh, cad.describe(cad.measure(mesh))
    except cad.CadError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "check_for_cad",
    "CAD check",
    "Says whether this model can be turned into a clean CAD part, with a score out of 100. "
    "MeshRight redraws the part from outlines and round holes, lays the result over the model and measures "
    "how closely the two match. It lists the steps it used, says where any mismatch is, and for curved, "
    "organic shapes explains why sculpting software is the better tool. Nothing is changed.",
    [],
)
def check_for_cad(mesh):
    from . import cad, cad_file

    try:
        return mesh, cad_file.check(mesh)["text"]
    except cad.CadError as exc:
        raise ActionError(str(exc)) from exc


@action(
    "rebuild_for_cad",
    "Rebuild as a clean part",
    "Replaces a scanned mechanical part with a clean version drawn from straight edges, true circles and "
    "round holes, and reports how closely it matches the scan. It suits plates, brackets and blocky parts. "
    "It closes holes and squares the part up first. It refuses when the match would be poor.",
    [],
)
def rebuild_for_cad(mesh):
    from . import cad, cad_file

    try:
        found = cad_file.check(mesh)
    except cad.CadError as exc:
        raise ActionError(str(exc)) from exc
    if found["verdict"] == "no":
        raise ActionError("Not rebuilt, the model is unchanged. " + found["text"])
    return found["made"].mesh, found["text"]

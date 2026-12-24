"""Make it printable: one press from a raw scan to a closed model on the bed."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import trimesh

from . import repair
from .intersections import TooComplex
from .progress import report
from .words import plain

# A surface that closes into something thinner than this on average (mm, or
# this share of its size when that is less) is a sheet: it needs a back, not a lid.
THIN_MM = 1.0
THIN_SHARE = 0.01
BACK_MM = 2.0
FLAT_SHARE = 0.03  # a loose open piece flatter than this share of its width is a bit of table
FILLED_SHARE = 1.1  # a rebuild with this much more inside it has filled a hollow
HOLLOW_SHARE = 0.05  # an inside wall round less than this share of the material is not worth keeping
MOVED_SHARE = 0.02  # a repair that moves the surface further than this share of the size went wrong


def _sound(mesh: trimesh.Trimesh) -> bool:
    """Closed, with exactly two triangles on every edge."""
    return bool(mesh.is_watertight) and not (repair.unique_rows(mesh.edges_sorted, len(mesh.vertices))[1] > 2).any()


def _tangled(mesh: trimesh.Trimesh) -> bool:
    from .analysis import MAX_CROSSING_CHECK_TRIANGLES

    if len(mesh.faces) > MAX_CROSSING_CHECK_TRIANGLES:
        return False
    try:
        return len(repair.self_intersecting_faces(mesh)) > 0
    except TooComplex:  # the check afterwards says that it was skipped
        return False


def _is_sheet(mesh: trimesh.Trimesh) -> bool:
    thickness = 2 * abs(float(mesh.volume)) / max(float(mesh.area), 1e-9)
    return thickness < min(THIN_MM, THIN_SHARE * float(mesh.extents.max()))


def _kept_shape(before: trimesh.Trimesh, after: trimesh.Trimesh) -> bool:
    return repair.surface_change(before, after) <= MOVED_SHARE * float(np.linalg.norm(before.extents))


def _with_back(surface: trimesh.Trimesh) -> tuple[trimesh.Trimesh, str]:
    """The open surface made solid, with what was done. Gaps get filled. The
    outline stays open, and so do round holes, which are part of the shape."""
    from .actions import thicken

    thick = max(BACK_MM, THIN_SHARE * float(surface.extents.max()))
    points = np.asarray(surface.vertices)
    gaps, rims = repair.hole_rims(surface)
    gaps = [replace(h, fill=h.fill and not repair.is_round_hole(points[np.unique(r)])) for h, r in zip(gaps, rims)]
    filled = sum(h.fill for h in gaps)
    said = f"gave the open surface a back, {plain(thick, 2)} mm thick"
    if filled:
        said = f"filled {filled} gap{'s' if filled != 1 else ''}; {said}"
    return thicken(repair.fill_holes(surface, gaps), thick)[0], said


def _one_layer(piece: trimesh.Trimesh, axes: np.ndarray) -> bool:
    """A bit of table has one side. A thin plate, ring or bracket has two that
    face opposite ways, so seen from above they cancel out."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        outline = ConvexHull(piece.vertices @ axes[:2].T).volume
    except QhullError:
        return True
    seen = piece.area_faces * (piece.face_normals @ axes[2])
    return float(np.abs(seen).sum()) < 1.3 * outline and abs(float(seen.sum())) > 0.5 * float(np.abs(seen).sum())


def _is_outline(surface: trimesh.Trimesh) -> bool:
    """Whether the biggest opening is the edge of an open surface, such as a
    face scan, and not a hole in the wall of an object."""
    holes = repair._hole_info(surface)
    return bool(holes) and (bool(holes[0].reason) or holes[0].across_mm > 0.5 * float(surface.extents.max()))


def _without_loose_sheets(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Drop flat open pieces that lie beside or under a real object: parts of
    the table that the scan picked up without joining them to the object."""
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    sizes = np.bincount(labels)
    big = np.flatnonzero(sizes >= max(8, 0.002 * len(mesh.faces)))
    if not 1 < len(big) <= 50:
        return mesh, 0
    sheets = []
    for label in big:
        piece = mesh.submesh([np.flatnonzero(labels == label)], append=True)
        _, spread, axes = np.linalg.svd(piece.vertices - piece.vertices.mean(axis=0), full_matrices=False)
        if not piece.is_watertight and spread[2] < FLAT_SHARE * spread[0] and _one_layer(piece, axes):
            sheets.append(label)
    if not sheets or len(sheets) == len(big):
        return mesh, 0
    kept = mesh.copy()
    kept.update_faces(~np.isin(labels, sheets))
    kept.remove_unreferenced_vertices()
    return kept, len(sheets)


def _filled_inside(before: trimesh.Trimesh, after: trimesh.Trimesh) -> bool:
    """Whether a rebuild turned a hollow model into a solid lump. A sealed
    hollow has an inside wall: a separate piece that faces inwards."""
    if not _sound(before) or abs(float(after.volume)) <= FILLED_SHARE * abs(float(before.volume)):
        return False
    labels = trimesh.graph.connected_component_labels(before.face_adjacency, node_count=len(before.faces))
    corners = before.triangles - before.bounds.mean(axis=0)
    volume = np.bincount(labels, weights=np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6)
    return -float(volume[volume < 0].sum()) > HOLLOW_SHARE * abs(float(before.volume))


def make_printable(mesh: trimesh.Trimesh, keep_flat: bool = False) -> tuple[trimesh.Trimesh, str]:
    from .actions import ActionError, place_on_bed, remove_base
    from .analysis import has_scan_table

    before: list[str] = []
    report(0.02, "Looking for problems")
    edges, use = repair.unique_rows(mesh.edges_sorted, len(mesh.vertices))
    if not keep_flat and has_scan_table(mesh, edges[use == 1]):
        report(0.05, "Taking off the scan table")
        mesh, _ = remove_base(mesh, min(0.5, 0.02 * float(mesh.extents[2])))
        before.append("took off the scan table")
    mesh, sheets = _without_loose_sheets(mesh)
    if sheets:
        before.append(f"took away {sheets} loose flat sheet{'s' if sheets != 1 else ''}")

    surface = mesh
    mesh, said = repair.cleanup(surface, close_open_edge=True)
    done = [said.removeprefix("Cleanup: ")] if said.startswith("Cleanup: ") else []

    stuck = False
    if not surface.is_watertight or not _sound(mesh) or done or _tangled(mesh):
        loose = repair.remove_debris(repair.tidy(surface))  # what has to survive the repair
        if _is_outline(loose) and (_is_sheet(mesh) or not _kept_shape(loose, mesh)):
            report(0.88, "Adding a back")
            try:
                backed, said = _with_back(loose)
            except (ActionError, ValueError):
                backed = None
            if backed is not None and _sound(backed):
                mesh = backed
                done = (["deleted loose bits"] if len(repair.tidy(surface).faces) > len(loose.faces) else []) + [said]
        stuck = _tangled(mesh)
        if not _sound(mesh) or not _kept_shape(loose, mesh) or stuck:
            report(0.92, "Rebuilding it as one solid")
            try:
                kept = _kept_shape(loose, mesh)
                solid, said = repair.make_solid(mesh if kept else loose)
                solid = repair.remove_debris(solid)
                if not _filled_inside(mesh, solid):
                    mesh, stuck = solid, False
                    if not kept:  # the clean-up went wrong and was not used, so it is not reported
                        done = ["deleted loose bits"] if len(loose.faces) < len(surface.faces) else []
                    done.append(said[0].lower() + said[1:])
            except ValueError:
                pass  # keep the cleaned model: the check lists what is still wrong

    if abs(float(np.asarray(mesh.bounds)[0][2])) > 0.01:
        mesh, _ = place_on_bed(mesh)
        done.append("put it on the bed")
    mesh = repair._collapse_slivers(repair.remove_debris(mesh))  # reducing detail can shed a crumb
    done = before + done
    if stuck:
        left = "Some triangles still cut through the surface. Rebuilding it would have filled the hollow inside, so that was left for you to decide"
        return mesh, f"Fixed what could be fixed: {'; '.join(done)}. {left}" if done else f"Could not finish this in one press. {left}"
    if not done:
        return mesh, "Nothing needed fixing"
    return mesh, "Made it printable: " + "; ".join(done)

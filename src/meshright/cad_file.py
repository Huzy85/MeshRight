"""Save for CAD: turn a scan of a simple part into the drawing steps a real CAD
file is made from.

The person presses one button. Everything a CAD file needs first (closing
holes, squaring the part up, redrawing it from outlines and round holes) is
done here on a copy, with the settings chosen for them, and the open model is
never changed. The answer is the list of steps with exact sizes, how well the
result matches the scan, and one plain sentence about it. The web page turns
the steps into a STEP file (see web/step_worker.js).
"""

from __future__ import annotations

import numpy as np
import trimesh

from . import cad, ready, rebuild, repair
from .cad import CadError
from .progress import report
from .words import plain

REPAIR_TRIANGLES = 60_000  # enough to close holes on without losing an edge
LIGHT_TRIANGLES = 10_000  # plenty to find flat faces and holes on, and quick
SAVE_ANYWAY = "You can still save it as STL or 3MF."


def recipe(made: rebuild.Rebuilt) -> dict:
    """The rebuild as exact numbers: outlines pulled along an axis from one
    level to another, and holes cut the same way. Millimetres."""
    steps = []
    for step in made.steps:
        loops = [
            {"circle": [float(v) for v in one["circle"]]} if "circle" in one
            else {"points": np.asarray(one["points"], dtype=float).tolist()}
            for one in step.loops
        ]
        steps.append({
            "op": "add" if step.kind == "extrude" else "cut",
            "axis": step.axis, "from": step.at[0], "to": step.at[1], "loops": loops,
        })
    return {"steps": steps, "volume": abs(float(made.mesh.volume))}


GUESS_MM = 2.0  # a wider gap could have hidden a hole, or the inside of the part


def _guesses(mesh: trimesh.Trimesh, said: str) -> str:
    """What the clean-up had to make up or take away, for the person to check.
    The match is measured on the closed copy, so it cannot see any of this."""
    found = []
    if "scan table" in said:
        found.append("The flat part at the bottom was taken off as the scan table.")
    elif "loose flat sheet" in said:
        found.append("A loose flat piece was left out.")
    wide = [h.across_mm for h in repair._hole_info(mesh) if h.across_mm >= min(GUESS_MM, 0.05 * float(mesh.extents.max()))]
    if wide:
        gaps = f"{len(wide)} gaps" if len(wide) != 1 else "a gap"
        found.append(
            f"The scan had {gaps} up to {plain(max(wide), 2)} mm wide, closed here with a plain surface. "
            "Check that no hole or hollow is missing."
        )
    return " ".join(found)


def _closed_copy(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, str]:
    """A closed copy, and a sentence about what was guessed to get there."""
    if mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0:
        return mesh, ""
    report(0.05, "Closing holes on a copy")
    try:
        light = mesh.copy()
        if len(light.faces) > REPAIR_TRIANGLES:  # repairs take far longer on a full scan
            light = repair.tidy(repair.reduce_detail(light, REPAIR_TRIANGLES))
        copy, said = ready.make_printable(light)
    except (ValueError, RuntimeError) as exc:
        raise CadError(f"The holes in this scan could not be closed well enough for a CAD file. {SAVE_ANYWAY}") from exc
    if not copy.is_watertight:
        raise CadError(f"The holes in this scan could not be closed well enough for a CAD file. {SAVE_ANYWAY}")
    return copy, _guesses(mesh, said)


def prepared(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, str]:
    """A copy that can be redrawn: no scan table, closed, light and square,
    and what had to be guessed for it."""
    solid, guessed = _closed_copy(mesh)
    report(0.35, "Squaring up a copy")
    if float(solid.extents.min()) < 1e-3 * float(solid.extents.max()):
        raise CadError(f"This is a flat sheet, and a CAD file needs a solid part. {SAVE_ANYWAY}")
    return cad.prepare(solid, LIGHT_TRIANGLES)[0], guessed


def _left_out(mesh: trimesh.Trimesh) -> str:
    """A sentence about separate pieces that the clean-up took away."""
    pieces = 0 if mesh.is_watertight else repair.plan_cleanup(mesh, crossing=None).debris_pieces
    if not pieces:
        return ""
    return f" {pieces:,} small loose piece{'s' if pieces != 1 else ''} beside it {'were' if pieces != 1 else 'was'} left out."


def check(mesh: trimesh.Trimesh) -> dict:
    """``rebuild.check`` for a model as it is, raw scans included. A part that
    is already closed and square is redrawn where it stands."""
    if mesh.is_watertight and len(mesh.faces) <= 2 * LIGHT_TRIANGLES:
        try:
            found = rebuild.check(mesh)
            if found["verdict"] != "no":
                return found
        except CadError:
            pass  # not standing square: the prepared copy is
    return rebuild.check(prepared(mesh)[0])


def make(mesh: trimesh.Trimesh) -> dict:
    """``verdict`` is reliable, partly or no. Only the first two carry a ``recipe``."""
    if len(mesh.faces) == 0:
        raise CadError("There is no model to save.")
    light, guessed = prepared(mesh)
    report(0.6, "Redrawing it with straight edges and round holes")
    too_curved = {
        "verdict": "no", "score": 0, "recipe": None,
        "text": "This scan is too curved or too rough for a CAD file. CAD files suit parts with flat sides, "
                f"straight edges and round holes. {SAVE_ANYWAY}",
    }
    found = rebuild.check(light)
    made = found["made"]
    if made is None or found["verdict"] == "no":
        return {**too_curved, "score": found["score"]}
    match = made.match
    share = f"{plain(min(99.9, 100 * match['within']), 3)}"
    if match["within"] >= 0.9995:
        share = "All"
    good = f"{share}{'' if share == 'All' else '%'} of it is within {plain(match['allowed'], 2)} mm of your scan."
    size = " × ".join(f"{v:.1f}" for v in made.mesh.extents)
    if found["verdict"] == "reliable":
        text = f"{good} Size: {size} mm. Detail finer than that may be missing."
    else:
        text = (f"Most of this part came out well, but one area does not match your scan: it is up to "
                f"{match['worst']:.1f} mm out. That is usually a slope, a rounded edge or a hole at an angle. "
                f"{'' if share == 'All' else good}").rstrip()
    text += _left_out(mesh) + (f" {guessed}" if guessed else "")
    verdict = "partly" if guessed else found["verdict"]
    return {"verdict": verdict, "score": found["score"], "recipe": recipe(made), "text": text}

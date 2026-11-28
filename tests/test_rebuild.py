"""Rebuilding a part from clean outlines, and the check that it matches.

Every shape is built in code with known sizes, so the rebuilt part is checked
against the truth.
"""

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from meshright import cad, rebuild
from meshright.actions import REGISTRY, ActionError, run_action

from .test_cad import HOLES, plate, scan_of_plate, solid, tilted


def prepared(mesh):
    return cad.prepare(mesh, 10_000)[0]


def stepped_block():
    """A block with a raised step, a hole down through it and one in from the side."""
    shape = m3.Manifold.cube([60.0, 40.0, 10.0]) + m3.Manifold.cube([25.0, 40.0, 12.0]).translate([0, 0, 10])
    shape -= m3.Manifold.cylinder(30, 4, 4, 64).translate([45, 8, -2])
    side = m3.Manifold.cylinder(80, 3, 3, 64).rotate([0, 90, 0]).translate([-10, 20, 5])
    return solid(shape - side)


def test_compare_same_part_is_zero():
    a = plate()
    got = rebuild.compare(a, a.copy())
    assert got["worst"] < 1e-6 and got["within"] == 1.0


def test_compare_sees_a_missing_hole():
    with_holes, without = plate(boss=False), plate(holes=(), boss=False)
    got = rebuild.compare(with_holes, without)
    # The drawing has plate across the 12 mm hole; its middle is 6 mm from the hole's wall.
    assert 5.5 < got["worst"] <= 6.01
    x, y, _ = got["worst_at"]
    assert any(np.hypot(x - hx, y - hy) < d / 2 + 0.2 for hx, hy, d in HOLES)


def test_compare_sees_a_shift():
    a = plate()
    b = a.copy()
    b.apply_translation([0.0, 0.0, 0.4])
    got = rebuild.compare(a, b)
    assert got["worst"] == pytest.approx(0.4, abs=0.02)


def test_plate_with_boss_is_rebuilt_exactly():
    truth = plate()
    part = prepared(tilted(truth, 12))
    made = rebuild.rebuild(part)
    assert made.good and made.axis == "z"
    assert [s.kind for s in made.steps] == ["extrude", "extrude"]
    assert made.steps[0].start == pytest.approx(0, abs=0.01) and made.steps[0].end == pytest.approx(6, abs=0.01)
    assert made.steps[1].end == pytest.approx(21, abs=0.01)
    circles = sorted(2 * one["circle"][2] for one in made.steps[0].loops if "circle" in one)
    assert circles == pytest.approx([5, 8, 12], abs=0.02)
    assert made.mesh.is_watertight
    assert made.mesh.volume == pytest.approx(truth.volume, rel=0.002)
    assert made.match["worst"] < 0.05


def test_scanned_plate_gets_straight_edges():
    part = prepared(tilted(scan_of_plate(0.05), 9))
    made = rebuild.rebuild(part)
    assert made.good
    slab = made.steps[0]
    edges = [one["points"] for one in slab.loops if "points" in one]
    assert len(edges) == 1 and len(edges[0]) == 4, "a scanned rectangle is drawn with four edges"
    width, depth = np.ptp(edges[0], axis=0)
    assert width == pytest.approx(80, abs=0.3) and depth == pytest.approx(50, abs=0.3)
    # Corners are square: every edge runs along an axis.
    ahead = np.roll(edges[0], -1, axis=0) - edges[0]
    assert all(min(abs(dx), abs(dy)) < 1e-9 for dx, dy in ahead)
    assert sorted(2 * one["circle"][2] for one in slab.loops if "circle" in one) == pytest.approx([8, 12], abs=0.1)
    assert made.match["most"] < 0.25
    assert len(made.mesh.faces) < 1500


def test_stepped_block_with_side_hole():
    truth = stepped_block()
    made = rebuild.rebuild(prepared(truth))
    assert made.good
    assert [s.kind for s in made.steps].count("hole") >= 1
    assert "Yes, this part" in rebuild.describe(made)
    assert made.mesh.volume == pytest.approx(truth.volume, rel=0.005)
    assert made.match["worst"] < 0.1


def test_cross_hole_in_a_hub_is_drilled_where_it_is():
    """A side hole away from the model's zero, across a tube: one drilling, right through."""
    shape = m3.Manifold.cube([60.0, 60.0, 6.0]).translate([-30, -30, 0]) + m3.Manifold.cylinder(18, 12, 12, 96)
    shape -= m3.Manifold.cylinder(30, 6, 6, 64).translate([0, 0, -5])
    shape -= m3.Manifold.cylinder(40, 2, 2, 48).rotate([0, 90, 0]).translate([-20, 0, 13])
    truth = solid(shape)
    made = rebuild.rebuild(prepared(truth))
    holes = [s for s in made.steps if s.kind == "hole"]
    assert made.good and len(holes) == 1 and "right through" in holes[0].text
    assert made.mesh.volume == pytest.approx(truth.volume, rel=0.005)
    assert made.match["worst"] < 0.1


def test_round_shape_is_refused_in_plain_words():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    with pytest.raises(cad.CadError, match="no large flat faces"):
        rebuild.rebuild(ball)


def test_shape_that_is_not_outlines_is_not_called_good():
    """A block with a domed top: outlines cannot draw the dome, and the match says so."""
    dome = m3.Manifold.sphere(30, 96).scale([1, 1, 0.5]).translate([30, 30, 10])
    shape = m3.Manifold.cube([60.0, 60.0, 10.0]) + (dome ^ m3.Manifold.cube([60.0, 60.0, 40.0]))
    made = rebuild.rebuild(prepared(solid(shape)))
    assert not made.good
    assert "Yes, this part" not in rebuild.describe(made)


def test_open_model_is_sent_to_make_solid():
    open_box = plate(boss=False)
    open_box.update_faces(np.arange(len(open_box.faces)) > 20)
    with pytest.raises(cad.CadError, match="Make Solid"):
        rebuild.rebuild(open_box)


def sloped(both: bool):
    """A plate with a sloped end, and with ``both`` a sloped side as well."""
    shape = m3.Manifold.cube([80.0, 50.0, 12.0])
    shape -= m3.Manifold.cube([30.0, 60.0, 30.0]).rotate([0, 35, 0]).translate([70, -5, 4])
    if both:
        shape -= m3.Manifold.cube([90.0, 30.0, 30.0]).rotate([-35, 0, 0]).translate([-5, 40, 4])
    return prepared(solid(shape))


def test_a_slope_is_drawn_from_the_side_it_shows_on():
    made = rebuild.rebuild(sloped(False))
    assert made.good and made.axis == "y" and rebuild.score(made.match) == 100


def test_slopes_two_ways_are_called_partly_and_located():
    found = rebuild.check(sloped(True))
    assert found["verdict"] == "partly" and 70 <= found["score"] < 95
    assert "CAD score" in found["text"] and "The mismatch is around" in found["text"]


def test_check_gives_an_organic_shape_a_low_score_and_sculpting_advice():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    found = rebuild.check(ball)
    assert found["verdict"] == "no" and found["score"] < 20 and found["made"] is None
    assert "sculpting program" in found["text"]


def test_check_scores_a_scanned_plate_as_reliable():
    found = rebuild.check(prepared(tilted(scan_of_plate(0.05), 9)))
    assert found["verdict"] == "reliable" and found["score"] >= 95
    assert found["text"].startswith("CAD score")


def test_actions_are_registered_with_plain_descriptions():
    for name in ("check_for_cad", "rebuild_for_cad"):
        entry = REGISTRY[name]
        assert "—" not in entry.description and "watertight" not in entry.description


def test_check_action_changes_nothing():
    base = prepared(plate())
    result, note = run_action(base, "check_for_cad", {})
    assert len(result.faces) == len(base.faces) and note.startswith("CAD score: 100 out of 100.")


def test_rebuild_action_returns_the_clean_part():
    result, note = run_action(prepared(tilted(scan_of_plate(0.05), 9)), "rebuild_for_cad", {})
    assert result.is_watertight and len(result.faces) < 1500 and "Yes, this part" in note


def test_rebuild_action_refuses_an_organic_shape_and_says_why():
    with pytest.raises(ActionError, match="sculpting program"):
        run_action(trimesh.creation.icosphere(subdivisions=3, radius=20), "rebuild_for_cad", {})

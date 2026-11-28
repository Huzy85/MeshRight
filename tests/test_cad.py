"""Getting a mesh ready for CAD: squaring up, measuring, and outline drawings.

Every shape here is built in code with known sizes, so each test checks the
answer against the truth and not against what the code happened to say.
"""

import itertools
import re
import xml.etree.ElementTree as ET

import manifold3d as m3
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from meshright import cad
from meshright.actions import REGISTRY, ActionError, run_action
from meshright.server import app

from .conftest import save

client = TestClient(app, base_url="http://127.0.0.1")

HOLES = ((15.0, 15.0, 8.0), (60.0, 30.0, 12.0), (40.0, 10.0, 5.0))  # x, y, diameter


def solid(shape) -> trimesh.Trimesh:
    data = shape.to_mesh()
    return trimesh.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=True)


def plate(holes=HOLES, size=(80.0, 50.0, 6.0), sides=64, boss=True) -> trimesh.Trimesh:
    """A plate with through holes and one round boss standing on top."""
    shape = m3.Manifold.cube(list(size))
    for x, y, d in holes:
        shape -= m3.Manifold.cylinder(size[2] + 4, d / 2, d / 2, sides).translate([x, y, -2])
    if boss:
        shape += m3.Manifold.cylinder(15, 5, 5, sides).translate([30, 35, size[2]])
    return solid(shape)


def tilted(mesh, degrees, axis=(1.0, 0.3, 0.2), shift=(13.0, -7.0, 22.0)):
    copy = mesh.copy()
    copy.apply_transform(trimesh.transformations.rotation_matrix(np.radians(degrees), axis))
    copy.apply_translation(shift)
    return copy


def noisy(mesh, amount, seed=3):
    fine = mesh.subdivide_to_size(1.5)
    rng = np.random.default_rng(seed)
    return trimesh.Trimesh(fine.vertices + rng.normal(0, amount, fine.vertices.shape), fine.faces, process=True)


def scan_of_plate(noise, seed=5):
    """The plate as a scanner would give it: fine, noisy, then reduced once so
    the triangles are uneven and not a neat grid."""
    from meshright import repair

    fine = plate(holes=HOLES[:2], boss=False).subdivide_to_size(0.5)
    rng = np.random.default_rng(seed)
    fine = trimesh.Trimesh(fine.vertices + rng.normal(0, noise, fine.vertices.shape), fine.faces, process=True)
    return repair.reduce_detail(fine, 80_000)


def holes_of(mesh):
    return sorted((r for r in cad.round_features(mesh) if r.hole), key=lambda r: r.diameter)


# ---------------------------------------------------------------- flat faces


def test_a_box_has_six_flat_faces_with_the_right_areas():
    box = trimesh.creation.box(extents=(30, 20, 10))
    flats = cad.flat_faces(box)
    assert len(flats) == 6
    assert sorted(round(f.area) for f in flats) == [200, 200, 300, 300, 600, 600]
    for f in flats:
        assert np.abs(f.normal).max() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("shape", [
    trimesh.creation.icosphere(subdivisions=4, radius=20),
    trimesh.creation.torus(20, 5),
    trimesh.creation.capsule(30, 8),
])
def test_round_shapes_have_no_flat_faces(shape):
    assert cad.flat_faces(shape) == []


@pytest.mark.parametrize("sides", [12, 24, 64, 200])
def test_a_cylinder_has_two_flat_ends_and_its_side_is_not_flat(sides):
    flats = cad.flat_faces(trimesh.creation.cylinder(10, 30, sections=sides))
    assert len(flats) == 2
    assert all(abs(f.normal[2]) > 0.999 for f in flats)


def test_a_hexagon_keeps_its_six_real_flats():
    nut = solid(m3.Manifold.cylinder(8, 10, 10, 6))
    assert len(cad.flat_faces(nut)) == 8


def test_flat_faces_that_blend_into_rounded_edges_are_kept():
    ball = m3.Manifold.sphere(3, 48)
    corners = itertools.product((0, 40), (0, 25), (0, 10))
    box = solid(m3.Manifold.batch_hull([ball.translate(list(c)) for c in corners]))
    flats = cad.flat_faces(box)
    assert len(flats) == 6
    # each face takes in a sliver of the rounded edge next to it, never less than the true flat
    for found, true in zip(sorted(f.area for f in flats), [250, 250, 400, 400, 1000, 1000]):
        assert true <= found <= true * 1.18
    assert sorted(round(abs(f.offset)) for f in flats) == [3, 3, 3, 13, 28, 43]


def test_flat_faces_survive_scan_noise():
    flats = cad.flat_faces(noisy(plate(boss=False), 0.03))
    big = [f for f in flats if f.area > 2000]
    assert len(big) == 2
    assert sorted(round(abs(f.offset)) for f in big) == [0, 6]


def test_an_empty_model_has_nothing_to_find():
    empty = trimesh.Trimesh()
    assert cad.flat_faces(empty) == []
    assert cad.round_features(empty) == []
    with pytest.raises(cad.CadError):
        cad.measure(empty)
    with pytest.raises(cad.CadError):
        cad.outline(empty)


# ---------------------------------------------------------------- squaring up


@pytest.mark.parametrize("seed", range(24))
def test_any_orientation_is_squared_to_the_axes(seed):
    base = plate()
    turned = base.copy()
    turned.apply_transform(trimesh.transformations.random_rotation_matrix(np.random.default_rng(seed).random(3)))
    result, done = cad.prepare(turned, 10_000)
    assert sorted(result.extents) == pytest.approx(sorted(base.extents), abs=0.01)
    assert done["squared"]
    assert done["turned"] < 100  # two small turns, never a flip


@pytest.mark.parametrize("degrees", [0.5, 3, 11, 27, 40])
def test_a_small_tilt_is_undone_without_changing_which_way_is_up(degrees):
    base = plate()
    result, done = cad.prepare(tilted(base, degrees), 10_000)
    assert result.extents == pytest.approx(base.extents, abs=0.01)
    assert done["turned"] == pytest.approx(degrees, abs=0.05)
    # the boss still points up
    assert max(r.end for r in cad.round_features(result) if not r.hole) == pytest.approx(21.0, abs=0.05)


def test_prepared_model_sits_on_zero_with_the_origin_under_its_middle():
    result, _ = cad.prepare(tilted(plate(), 17), 10_000)
    low, high = result.bounds
    assert low[2] == pytest.approx(0, abs=1e-6)
    assert low[0] + high[0] == pytest.approx(0, abs=1e-6)
    assert low[1] + high[1] == pytest.approx(0, abs=1e-6)


def test_prepare_leaves_the_original_untouched():
    base = tilted(plate(), 17)
    before = base.vertices.copy()
    cad.prepare(base, 10_000)
    assert np.array_equal(base.vertices, before)


def test_a_shape_without_flat_faces_is_not_turned():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=20)
    result, done = cad.prepare(ball, 10_000)
    assert done["turned"] == 0
    assert not done["squared"]
    assert result.extents == pytest.approx(ball.extents, abs=1e-6)


def test_a_part_with_one_flat_direction_is_squared_by_its_outline():
    """A flat bar with rounded long edges has only two flat faces; the long
    side must still end up along an axis."""
    bar = solid(m3.Manifold.cube([60, 12, 4]))
    result, _ = cad.prepare(tilted(bar, 31, axis=(0, 0, 1)), 10_000)
    assert sorted(result.extents) == pytest.approx([4, 12, 60], abs=0.01)


def test_prepare_cuts_a_heavy_model_down_and_keeps_its_size():
    heavy = plate().subdivide_to_size(0.6)
    assert len(heavy.faces) > 100_000
    result, done = cad.prepare(tilted(heavy, 9), 10_000)
    assert done["before"] == len(heavy.faces)
    assert done["after"] == len(result.faces) <= 11_000
    assert result.extents == pytest.approx([80, 50, 21], abs=0.1)
    found = holes_of(result)
    assert [round(r.diameter, 1) for r in found] == pytest.approx([5, 8, 12], abs=0.15)


def test_squaring_survives_scan_noise():
    base = plate(boss=False)
    result, done = cad.prepare(tilted(noisy(base, 0.03), 14), 20_000)
    assert done["turned"] == pytest.approx(14, abs=0.3)
    assert result.extents == pytest.approx(base.extents, abs=0.5)


# ---------------------------------------------------------------- round holes and shafts


def test_holes_and_boss_are_measured_exactly():
    found = cad.round_features(plate())
    holes = sorted((r for r in found if r.hole), key=lambda r: r.diameter)
    assert [r.diameter for r in holes] == pytest.approx([5, 8, 12], abs=0.01)
    assert [r.centre for r in holes] == [pytest.approx((40, 10), abs=0.01), pytest.approx((15, 15), abs=0.01),
                                         pytest.approx((60, 30), abs=0.01)]
    for r in holes:
        assert (r.axis, r.start, r.end) == ("z", pytest.approx(0, abs=0.02), pytest.approx(6, abs=0.02))
    (boss,) = [r for r in found if not r.hole]
    assert boss.diameter == pytest.approx(10, abs=0.01)
    assert boss.centre == pytest.approx((30, 35), abs=0.01)
    assert (boss.start, boss.end) == (pytest.approx(6, abs=0.02), pytest.approx(21, abs=0.02))


@pytest.mark.parametrize("diameter", [1.0, 2.5, 6.0, 20.0, 40.0])
@pytest.mark.parametrize("sides", [24, 48, 128])
def test_hole_diameter_across_sizes_and_mesh_fineness(diameter, sides):
    (hole,) = holes_of(plate(holes=((40, 25, diameter),), sides=sides, boss=False))
    # a many-sided hole is measured across its corners and flats, so a coarse one reads a touch small
    assert hole.diameter == pytest.approx(diameter, rel=0.004)
    assert hole.centre == pytest.approx((40, 25), abs=0.01)


def test_a_blind_hole_reports_its_depth():
    shape = m3.Manifold.cube([40, 40, 20]) - m3.Manifold.cylinder(30, 4, 4, 64).translate([20, 20, 13])
    (hole,) = holes_of(solid(shape))
    assert hole.diameter == pytest.approx(8, abs=0.01)
    assert (hole.start, hole.end) == (pytest.approx(13, abs=0.03), pytest.approx(20, abs=0.03))


def test_a_counterbored_hole_is_two_holes_on_one_centre():
    shape = m3.Manifold.cube([40, 40, 12])
    shape -= m3.Manifold.cylinder(20, 3, 3, 64).translate([20, 20, -2])
    shape -= m3.Manifold.cylinder(20, 6, 6, 64).translate([20, 20, 8])
    narrow, wide = holes_of(solid(shape))
    assert (narrow.diameter, wide.diameter) == (pytest.approx(6, abs=0.01), pytest.approx(12, abs=0.01))
    assert (narrow.start, narrow.end) == (pytest.approx(0, abs=0.03), pytest.approx(8, abs=0.03))
    assert (wide.start, wide.end) == (pytest.approx(8, abs=0.03), pytest.approx(12, abs=0.03))
    assert narrow.centre == pytest.approx(wide.centre, abs=0.01)


@pytest.mark.parametrize("axis,turn", [("x", (0, 90, 0)), ("y", (-90, 0, 0))])
def test_holes_along_the_other_two_axes(axis, turn):
    shape = m3.Manifold.cube([40, 30, 20]) - m3.Manifold.cylinder(60, 3.5, 3.5, 64).translate([20, 15, -5])
    (hole,) = holes_of(solid(shape.rotate(list(turn))))
    assert hole.axis == axis
    assert hole.diameter == pytest.approx(7, abs=0.01)
    assert hole.length == pytest.approx(20, abs=0.05)


def test_a_hole_through_a_thin_sheet_is_found():
    (hole,) = holes_of(plate(holes=((40, 25, 6),), size=(80, 50, 0.8), boss=False))
    assert hole.diameter == pytest.approx(6, abs=0.01)
    assert hole.length == pytest.approx(0.8, abs=0.02)


@pytest.mark.parametrize("shape", [
    trimesh.creation.icosphere(subdivisions=4, radius=20),
    trimesh.creation.torus(20, 5),
    trimesh.creation.cone(10, 30, sections=64),
    trimesh.creation.box(extents=(30, 20, 10)),
])
def test_balls_rings_cones_and_boxes_have_no_holes_or_shafts(shape):
    assert cad.round_features(shape) == []


def test_a_plain_cylinder_is_one_shaft():
    (shaft,) = cad.round_features(trimesh.creation.cylinder(10, 30, sections=64))
    assert not shaft.hole
    assert (shaft.axis, shaft.diameter, shaft.length) == ("z", pytest.approx(20, abs=0.02), pytest.approx(30, abs=0.05))


@pytest.mark.parametrize("noise", [0.02, 0.05, 0.1])
def test_holes_are_found_on_an_uneven_noisy_scan(noise):
    found = holes_of(scan_of_plate(noise))
    assert [r.diameter for r in found] == pytest.approx([8, 12], abs=0.15)
    assert [r.centre for r in found] == [pytest.approx((15, 15), abs=0.1), pytest.approx((60, 30), abs=0.1)]


def test_holes_survive_scan_noise():
    found = holes_of(noisy(plate(holes=HOLES[:2], boss=False), 0.03))
    assert [r.diameter for r in found] == pytest.approx([8, 12], abs=0.1)
    assert [r.centre for r in found] == [pytest.approx((15, 15), abs=0.1), pytest.approx((60, 30), abs=0.1)]


def test_a_tilted_part_is_measured_right_after_prepare():
    result, _ = cad.prepare(tilted(plate(), 19), 10_000)
    assert [r.diameter for r in holes_of(result)] == pytest.approx([5, 8, 12], abs=0.01)


# ---------------------------------------------------------------- measurements in words


def test_measurements_read_as_plain_words():
    note = cad.describe(cad.measure(plate()))
    assert "Overall size: 80.00 mm left to right, 50.00 mm front to back, 21.00 mm tall." in note
    assert "Hole 12.00 mm across, running bottom to top for 6.00 mm" in note
    assert "Centre: left to right 60.00 mm, front to back 30.00 mm." in note
    assert "Round shaft 10.00 mm across" in note
    assert "Facing up: at 6.00 mm" in note
    assert "approximate" not in note
    assert "—" not in note and "watertight" not in note


def test_positions_are_measured_from_the_corner_wherever_the_model_sits():
    here = cad.describe(cad.measure(plate()))
    moved = plate()
    moved.apply_translation((-300, 120, 45))
    assert cad.describe(cad.measure(moved)) == here


def test_a_tilted_part_is_flagged_as_approximate():
    note = cad.describe(cad.measure(tilted(plate(), 6)))
    assert "approximate" in note and "Prepare for CAD" in note


def test_a_shape_with_nothing_to_measure_says_so():
    note = cad.describe(cad.measure(trimesh.creation.icosphere(subdivisions=3, radius=10)))
    assert "No flat faces were found" in note
    assert "No round holes or shafts were found" in note


def test_small_areas_are_not_rounded_to_zero():
    tiny = trimesh.creation.box(extents=(2, 1, 0.5))
    note = cad.describe(cad.measure(tiny))
    assert "(0 mm2)" not in note and "(2 mm2)" in note


# ---------------------------------------------------------------- outlines


def read_dxf(text):
    """A small independent reader for the drawings MeshRight writes."""
    lines = text.splitlines()
    assert len(lines) % 2 == 0
    pairs = [(int(code), value) for code, value in zip(lines[::2], lines[1::2])]
    assert pairs[-1] == (0, "EOF")
    circles, loops, current = [], [], None
    kind = None
    point = {}
    for code, value in pairs:
        if code == 0:
            if kind == "CIRCLE":
                circles.append((point[10], point[20], point[40]))
            elif kind == "VERTEX":
                current["points"].append((point[10], point[20]))
            elif kind == "POLYLINE":
                current = {"closed": point.get(70, 0) == 1, "points": []}
            elif kind == "SEQEND":
                loops.append(current)
            kind, point = value, {}
        elif code in (10, 20, 40, 70):
            point[code] = float(value)
    return circles, loops


def area(points):
    p = np.asarray(points)
    return abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))) / 2


def test_outline_of_a_box_is_one_rectangle():
    shape = cad.outline(trimesh.creation.box(extents=(30, 20, 10)), "z", 0.5)
    (path,) = shape.paths
    assert path.closed and path.circle is None
    assert len(path.points) == 4
    assert area(path.points) == pytest.approx(600)
    assert shape.height == pytest.approx(5) and shape.span == pytest.approx(10)


def test_outline_of_the_plate_has_true_circles_for_its_holes():
    shape = cad.outline(plate(), "z", 0.1)
    assert len(shape.paths) == 4 and shape.circles == 3
    radii = sorted(p.circle[2] for p in shape.paths if p.circle)
    assert radii == pytest.approx([2.5, 4, 6], abs=0.01)
    (outer,) = [p for p in shape.paths if not p.circle]
    assert len(outer.points) == 4 and area(outer.points) == pytest.approx(4000)


@pytest.mark.parametrize("axis,size", [("x", (50, 21)), ("y", (80, 21)), ("z", (80, 50))])
def test_outline_from_each_side_has_the_right_overall_size(axis, size):
    shape = cad.outline(trimesh.creation.box(extents=(80, 50, 21)), axis, 0.4)
    assert tuple(shape.high - shape.low) == pytest.approx(size, abs=0.01)


def test_outline_keeps_curves_within_a_fiftieth_of_a_millimetre():
    ring = solid(m3.Manifold.cylinder(5, 30, 30, 720) - m3.Manifold.cube([20, 20, 20], True))
    shape = cad.outline(ring, "z", 0.5)
    assert shape.circles == 1
    oval = solid(m3.Manifold.cylinder(5, 30, 30, 720).scale([1, 0.6, 1]))
    (path,) = cad.outline(oval, "z", 0.5).paths
    assert path.circle is None and len(path.points) < 300
    assert area(path.points) == pytest.approx(np.pi * 30 * 18, rel=0.002)


@pytest.mark.parametrize("at", [0.0, 1.0, -3, 7])
def test_a_cut_at_the_very_top_or_bottom_still_crosses_the_model(at):
    shape = cad.outline(trimesh.creation.box(extents=(30, 20, 10)), "z", at)
    assert area(shape.paths[0].points) == pytest.approx(600)


def test_an_open_model_gives_an_open_line_and_says_so():
    box = trimesh.creation.box(extents=(30, 20, 10))
    side = np.flatnonzero(np.abs(box.face_normals[:, 0] - 1) < 1e-6)
    opened = trimesh.Trimesh(box.vertices, np.delete(box.faces, side, axis=0), process=False)
    shape = cad.outline(opened, "z", 0.5)
    assert [p.closed for p in shape.paths] == [False]


def test_outline_refuses_a_direction_that_is_not_an_axis():
    with pytest.raises(cad.CadError):
        cad.outline(trimesh.creation.box(extents=(1, 1, 1)), "w", 0.5)


def test_dxf_reads_back_with_the_same_shapes():
    shape = cad.outline(plate(), "z", 0.1)
    text = cad.to_dxf(shape)
    assert "AC1009" in text and "$INSUNITS" in text
    circles, loops = read_dxf(text)
    assert sorted(round(r, 3) for _, _, r in circles) == pytest.approx([2.5, 4, 6], abs=0.01)
    assert sorted((round(x), round(y)) for x, y, _ in circles) == [(15, 15), (40, 10), (60, 30)]
    (loop,) = loops
    assert loop["closed"] and area(loop["points"]) == pytest.approx(4000)


def test_svg_is_true_size_in_millimetres():
    shape = cad.outline(plate(), "z", 0.1)
    root = ET.fromstring(cad.to_svg(shape))
    assert root.attrib["width"] == "82mm" and root.attrib["height"] == "52mm"
    assert root.attrib["viewBox"] == "0 0 82 52"
    ns = "{http://www.w3.org/2000/svg}"
    circles = root.findall(f".//{ns}circle")
    assert sorted(float(c.attrib["r"]) for c in circles) == pytest.approx([2.5, 4, 6], abs=0.01)
    # SVG counts down the page: the hole at y=10 sits near the bottom of a 52 mm sheet
    small = min(circles, key=lambda c: float(c.attrib["r"]))
    assert (float(small.attrib["cx"]), float(small.attrib["cy"])) == pytest.approx((41, 41), abs=0.01)
    assert len(root.findall(f".//{ns}path")) == 1


def test_drawings_never_contain_bad_numbers():
    for at in np.linspace(0, 1, 9):
        shape = cad.outline(tilted(plate(), 23), "z", float(at))
        for text in (cad.to_dxf(shape), cad.to_svg(shape)):
            assert not re.search(r"nan|inf|e[+-]\d", text, re.IGNORECASE)


# ---------------------------------------------------------------- the two actions


def test_the_actions_are_registered_with_plain_descriptions():
    for name in ("prepare_for_cad", "measure_for_cad"):
        entry = REGISTRY[name]
        assert "—" not in entry.description and "watertight" not in entry.description


def test_prepare_for_cad_action_reports_what_it_did():
    result, note = run_action(tilted(plate().subdivide_to_size(1.0), 12), "prepare_for_cad", {"triangles": 8000})
    assert len(result.faces) <= 8800
    assert re.search(r"Reduced from [\d,]+ to [\d,]+ triangles\.", note)
    assert "Turned it 12.0 degrees" in note
    assert "80.00 mm left to right, 50.00 mm front to back, 21.00 mm tall" in note
    assert "holes" not in note


def test_prepare_for_cad_warns_when_the_model_is_open(cube_with_hole):
    _, note = run_action(cube_with_hole, "prepare_for_cad", {"triangles": 10000})
    assert "still has holes" in note and "Make Solid" in note


def test_prepare_for_cad_refuses_silly_triangle_counts(cube):
    with pytest.raises(ActionError):
        run_action(cube, "prepare_for_cad", {"triangles": 5})


def test_measure_for_cad_action_changes_nothing():
    base = plate()
    before = base.vertices.copy()
    result, note = run_action(base, "measure_for_cad", {})
    assert np.array_equal(result.vertices, before)
    assert "Hole 8.00 mm across" in note


# ---------------------------------------------------------------- through the server


def open_doc(mesh, tmp_path):
    with open(save(mesh, tmp_path), "rb") as fh:
        res = client.post("/api/open", files={"file": ("part.stl", fh)})
    assert res.status_code == 200
    return res.json()["doc_id"]


def test_server_runs_both_actions_and_undo_restores(tmp_path):
    doc = open_doc(tilted(plate(), 12), tmp_path)
    data = client.post(f"/api/doc/{doc}/action", json={"action": "prepare_for_cad", "params": {"triangles": 10000}}).json()
    assert data["stats"]["size_mm"] == pytest.approx([80, 50, 21], abs=0.01)
    measured = client.post(f"/api/doc/{doc}/action", json={"action": "measure_for_cad"})
    assert measured.status_code == 200
    assert client.post(f"/api/doc/{doc}/undo").status_code == 200


def test_server_serves_the_outline_as_svg_and_dxf(tmp_path):
    doc = open_doc(plate(), tmp_path)
    svg = client.get(f"/api/doc/{doc}/outline?axis=z&at=0.1&format=svg")
    assert svg.status_code == 200 and svg.headers["content-type"].startswith("image/svg+xml")
    assert svg.headers["x-outline-shapes"] == "4" and svg.headers["x-outline-circles"] == "3"
    assert svg.headers["x-outline-open"] == "0"
    assert "content-disposition" not in svg.headers
    ET.fromstring(svg.text)
    dxf = client.get(f"/api/doc/{doc}/outline?axis=z&at=0.1&format=dxf&download=true")
    assert dxf.status_code == 200
    assert "part-outline-z" in dxf.headers["content-disposition"] and ".dxf" in dxf.headers["content-disposition"]
    assert len(read_dxf(dxf.text)[0]) == 3


@pytest.mark.parametrize("query", ["axis=w", "format=pdf", "at=nan", "at=banana"])
def test_server_refuses_bad_outline_requests(tmp_path, query):
    doc = open_doc(trimesh.creation.box(extents=(10, 10, 10)), tmp_path)
    assert client.get(f"/api/doc/{doc}/outline?{query}").status_code in (400, 422)


def test_outline_for_a_missing_model_is_not_found():
    assert client.get("/api/doc/nope/outline").status_code == 404


def test_prepare_on_a_noisy_scan_reduces_and_keeps_the_part_true():
    result, done = cad.prepare(tilted(scan_of_plate(0.05), 8), 10_000)
    assert done["after"] <= 10_500 < done["before"] and not done["held"]
    assert result.extents == pytest.approx([80, 50, 6], abs=0.5)
    assert [r.diameter for r in holes_of(result)] == pytest.approx([8, 12], abs=0.3)


def test_prepare_stops_reducing_before_it_eats_the_holes():
    """On a flat part with very little noise the reducer, pushed to the count
    asked for, removes the holes. Prepare must stop short and say so."""
    scan = scan_of_plate(0.02)
    result, done = cad.prepare(scan, 10_000)
    assert done["after"] < done["before"]
    assert result.is_watertight
    assert [r.diameter for r in holes_of(result)] == pytest.approx([8, 12], abs=0.15)
    assert result.volume == pytest.approx(scan.volume, rel=0.01)
    if done["held"]:
        _, note = run_action(scan, "prepare_for_cad", {"triangles": 10_000})
        assert "going lower would have changed the shape" in note


def test_prepare_leaves_a_light_model_at_its_own_triangle_count():
    base = plate()
    result, done = cad.prepare(base, 10_000)
    assert done["before"] == done["after"] == len(base.faces)


# ---------------------------------------------------------------- for AI apps (MCP)


def test_mcp_writes_an_outline_drawing(tmp_path):
    from meshright import mcp_server

    path = save(plate(), tmp_path, "bracket.stl")
    result = mcp_server.export_outline(str(path), at=0.1)
    assert result["output"].endswith("bracket-outline.dxf")
    assert (result["shapes"], result["circles"], result["open_lines"]) == (4, 3, 0)
    assert len(read_dxf(open(result["output"]).read())[0]) == 3
    assert "already exists" in mcp_server.export_outline(str(path), at=0.1)["error"]
    assert "error" not in mcp_server.export_outline(str(path), at=0.1, overwrite=True)
    svg = mcp_server.export_outline(str(path), format="svg", axis="x")
    ET.parse(svg["output"])
    assert "dxf or svg" in mcp_server.export_outline(str(path), format="pdf")["error"]
    assert "error" in mcp_server.export_outline(str(path), axis="w")
    assert "No such file" in mcp_server.export_outline(str(tmp_path / "missing.stl"))["error"]


def test_mcp_lists_the_cad_actions_and_runs_them(tmp_path):
    from meshright import mcp_server

    assert {"prepare_for_cad", "measure_for_cad"} <= {a["name"] for a in mcp_server.list_actions()}
    path = save(tilted(plate(), 12), tmp_path, "bracket.stl")
    done = mcp_server.apply_actions(str(path), [{"name": "prepare_for_cad"},
                                                {"name": "measure_for_cad"}], format="stl")
    assert "error" not in done
    assert "Hole 12.00 mm across" in str(done)


# ---------------------------------------------------------------- real mechanical parts

from pathlib import Path  # noqa: E402

CACHE = Path(__file__).parent.parent / "tools" / "library-cache"


def real(name):
    path = CACHE / f"{name}.stl"
    if not path.exists():
        pytest.skip(f"{path.name} has not been downloaded (run the slow tests once)")
    return trimesh.load(str(path), force="mesh")


def test_real_plate_gives_its_six_holes():
    found = cad.measure(real("plate_holes"))
    assert found["size"] == pytest.approx([203.2, 304.8, 12.7], abs=0.01)
    holes = [r for r in found["rounds"] if r.hole]
    assert len(holes) == 6 and all(r.axis == "z" for r in holes)
    assert sorted(round(r.diameter, 2) for r in holes) == [6.75] * 5 + [11.11]
    corners = sorted((round(r.centre[0], 1), round(r.centre[1], 1)) for r in holes if r.length > 9)
    assert corners == [(39.9, 47.8), (39.9, 257.0), (163.3, 47.8), (163.3, 257.0)]


def test_real_plate_tilted_comes_back_square_with_the_same_holes():
    result, done = cad.prepare(tilted(real("plate_holes"), 21), 10_000)
    assert sorted(result.extents) == pytest.approx([12.7, 203.2, 304.8], abs=0.02)
    assert sorted(round(r.diameter, 2) for r in cad.round_features(result) if r.hole) == [6.75] * 5 + [11.11]
    shape = cad.outline(result, "z", 0.25)
    assert shape.circles == 5 and all(p.closed for p in shape.paths)


def test_real_small_part_is_measured_at_its_own_scale():
    found = cad.measure(real("featuretype"))
    assert found["size"] == pytest.approx([5, 2.5, 1.375], abs=0.001)
    sizes = sorted({round(r.diameter, 2) for r in found["rounds"] if r.hole})
    assert sizes == [0.27, 0.39, 0.44]
    assert sum(1 for r in found["rounds"] if r.hole) == 17
    for axis in "xyz":
        for at in (0.1, 0.5, 0.9):
            shape = cad.outline(real("featuretype"), axis, at)
            assert shape.paths and all(p.closed for p in shape.paths)

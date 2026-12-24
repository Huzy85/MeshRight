"""Faults the second December audit found, each kept from coming back."""

import numpy as np
import pytest
import trimesh

from meshright import analysis, cad_file, ready, repair
from meshright.actions import run_action
from meshright.finer import split_long_edges


def fine(mesh, longest):
    v, f = split_long_edges(mesh.vertices, mesh.faces, longest)
    return trimesh.Trimesh(v, f, process=True)


def without(mesh, spot, radius):
    out = mesh.copy()
    out.update_faces(np.linalg.norm(out.triangles_center - spot, axis=1) > radius)
    out.remove_unreferenced_vertices()
    return out


def hollow_box():
    outer, inner = trimesh.creation.box([60] * 3), trimesh.creation.box([50] * 3)
    inner.invert()
    return trimesh.util.concatenate([outer, inner])


def spiked_hollow_box():
    box = fine(hollow_box(), 6)
    v = box.vertices.copy()
    k = int(np.argmax(v[:, 0] - np.abs(v[:, 1]) - np.abs(v[:, 2])))
    v[k] *= -1.3
    box = trimesh.Trimesh(v, box.faces, process=False)
    box.apply_translation([0, 0, -box.bounds[0][2]])
    return box


@pytest.mark.parametrize("missing", [[0, 700], [0, 700, 1100]])
def test_only_the_picked_one_of_equal_holes_is_filled(missing):
    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    keep = np.ones(len(ball.faces), dtype=bool)
    keep[missing] = False
    ball.update_faces(keep)
    holes, _ = repair.hole_rims(ball)
    result, _ = run_action(ball, "fill_picked", {"points": [ball.vertices[holes[0].corner].tolist()]})
    assert {h.corner for h in repair._hole_info(ball)} != set()
    assert len(repair._hole_info(result)) == len(missing) - 1


def test_a_solid_inside_a_hollow_stays_solid():
    ball = trimesh.creation.icosphere(subdivisions=2, radius=12)
    model = trimesh.util.concatenate([hollow_box(), ball])
    assert repair.fix_normals(model).volume == pytest.approx(model.volume)
    model.invert()  # all of it the wrong way round
    assert repair.fix_normals(model).volume == pytest.approx(-model.volume)


@pytest.mark.parametrize("gap", [False, True])
def test_a_hollow_model_is_not_filled_to_get_rid_of_a_tangle(gap):
    box = spiked_hollow_box()
    if gap:
        box = without(box, [0, 0, float(box.bounds[1][2])], 4)
    result, note = ready.make_printable(box)
    assert abs(result.volume) < 110_000
    assert "Nothing needed" not in note and "still cut through" in note
    assert any(i.code == "self_intersections" for i in analysis.analyze(result).issues)


def test_a_thin_part_with_two_sides_is_not_a_bit_of_table():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=20)
    ring = fine(trimesh.creation.annulus(r_min=22, r_max=30, height=1.0), 3)
    ring.apply_translation([60, 0, 0])
    model = trimesh.util.concatenate([ball, without(ring, [86, 0, 0.5], 2.5)])
    result, note = ready.make_printable(model)
    assert "sheet" not in note
    assert result.extents[0] == pytest.approx(model.extents[0], abs=0.5)


def test_a_loose_bit_of_table_still_goes():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=20)
    xs = np.linspace(0, 40, 21)
    grid = np.array([[x, y, 0] for x in xs for y in xs], dtype=float) + [40, -20, -20]
    n = len(xs)
    faces = [t for i in range(n - 1) for j in range(n - 1) for t in ([i * n + j, i * n + n + j, i * n + j + 1], [i * n + n + j, i * n + n + j + 1, i * n + j + 1])]
    table = trimesh.Trimesh(grid, faces, process=False)
    result, note = ready.make_printable(trimesh.util.concatenate([ball, table]))
    assert "loose flat sheet" in note and result.extents[0] == pytest.approx(40, abs=0.5)


def test_the_table_receipt_looks_at_the_bottom_only():
    part = trimesh.creation.cylinder(radius=15, height=40, sections=64)
    table = trimesh.creation.box([120, 120, 1])
    table.apply_translation([0, 0, -20.2])
    import manifold3d

    def solid(m):
        return manifold3d.Manifold(manifold3d.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))

    joined = (solid(part) + solid(table)).to_mesh()
    scan = fine(trimesh.Trimesh(joined.vert_properties[:, :3], joined.tri_verts), 3)
    scan.update_faces(scan.triangles_center[:, 2] > scan.bounds[0][2] + 0.01)
    scan = without(scan, [0, 0, 20], 6)
    result, note = run_action(scan, "remove_base", {})
    assert not result.is_watertight
    assert "sealed flat, level with the table" in note


def test_step_says_what_it_guessed():
    import manifold3d

    plate = manifold3d.Manifold.cube([80, 50, 10])
    for x in (20, 60):
        plate = plate - manifold3d.Manifold.cylinder(30, 5, 5, 48).translate([x, 25, -5])
    made = plate.to_mesh()
    whole = fine(trimesh.Trimesh(made.vert_properties[:, :3], made.tri_verts), 3)
    assert cad_file.make(whole)["verdict"] == "reliable"
    c, n = whole.triangles_center, whole.face_normals
    bore = (np.abs(n[:, 2]) < 0.1) & (np.minimum(np.hypot(c[:, 0] - 20, c[:, 1] - 25), np.hypot(c[:, 0] - 60, c[:, 1] - 25)) < 5.2)
    open_scan = whole.copy()
    open_scan.update_faces(~bore)
    made = cad_file.make(open_scan)
    assert made["verdict"] != "reliable"
    assert "no hole or hollow is missing" in made["text"]


@pytest.mark.parametrize("turn, noise", [(0, 0), (25, 0), (25, 0.04)])
def test_a_missing_underside_keeps_the_holes_through_the_part(turn, noise):
    import manifold3d

    plate = manifold3d.Manifold.cube([80, 50, 10])
    for x in (20, 60):
        plate = plate - manifold3d.Manifold.cylinder(30, 5, 5, 48).translate([x, 25, -5])
    made = plate.to_mesh()
    scan = fine(trimesh.Trimesh(made.vert_properties[:, :3], made.tri_verts), 2)
    volume = scan.volume
    scan.update_faces(scan.triangles_center[:, 2] > 0.01)
    scan.remove_unreferenced_vertices()
    scan.vertices += np.random.default_rng(1).normal(0, noise, scan.vertices.shape)
    scan.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), [1, 0.3, 0]))
    result, note = ready.make_printable(scan)
    assert result.is_watertight and "open end" in note
    assert result.volume == pytest.approx(volume, rel=0.01)
    assert result.euler_number == -2  # two holes right through


def test_only_a_sealed_hollow_counts_as_filled():
    """A broken solid can measure too small. Its rebuild is bigger, and right."""
    small, big = trimesh.creation.box([10] * 3), trimesh.creation.box([12] * 3)
    assert not ready._filled_inside(small, big)
    assert ready._filled_inside(hollow_box(), trimesh.creation.box([60] * 3))


def test_filling_survives_when_the_last_hole_goes_with_a_pinch(monkeypatch):
    ball = without(trimesh.creation.icosphere(subdivisions=3, radius=20), [0, 0, 20], 6)
    monkeypatch.setattr(repair, "_open_pinches", lambda mesh, holes: (mesh, []))
    holes = repair._hole_info(ball)
    assert repair.fill_holes(ball, holes) is ball

"""Make it printable: one press, whatever the scan needs."""

import numpy as np
import pytest
import trimesh

from meshright import repair, samples
from meshright.actions import ActionError, run_action
from meshright.analysis import analyze, has_scan_table
from meshright.finer import TooFine, small_pieces, split_long_edges
from meshright.patch import HoleError, patch_hole
from meshright.words import plain


def ball(radius=30.0):
    return trimesh.creation.icosphere(subdivisions=5, radius=radius)


def with_hole(mesh, centre, radius, jagged=0.0, seed=5):
    rng = np.random.default_rng(seed)
    far = np.linalg.norm(mesh.triangles_center - centre, axis=1)
    mesh = mesh.copy()
    mesh.update_faces(far > radius * (1 + jagged * rng.uniform(-1, 1, len(far))))
    mesh.remove_unreferenced_vertices()
    return max(mesh.split(only_watertight=False), key=lambda m: len(m.faces))


def fill_all(mesh):
    return repair.fill_holes(mesh, [repair.replace(h, fill=True) for h in repair._hole_info(mesh)])


def tube():
    whole = trimesh.creation.cylinder(10, 40, sections=64).subdivide_to_size(2.5)
    cut = whole.copy()
    cut.update_faces(cut.triangles_center[:, 2] > -19.9)
    cut.remove_unreferenced_vertices()
    return cut


@pytest.mark.parametrize("name", ["broken_scan", "scan_on_table", "face_relief"])
def test_every_broken_sample_is_ready_after_one_press(name):
    mesh = getattr(samples, name)()
    before = analyze(mesh)
    done, receipt = run_action(mesh, "make_printable")
    after = analyze(done)
    assert before.score < 70
    assert after.score >= 95
    assert done.is_watertight
    assert not {"holes", "non_manifold", "self_intersections", "scan_table", "off_bed"} & {i.code for i in after.issues}
    assert receipt.startswith("Made it printable: ")


def test_the_table_goes_and_the_bottom_is_flat():
    mesh = samples.scan_on_table()
    done, receipt = run_action(mesh, "make_printable")
    assert "took off the scan table" in receipt
    edges, use = repair.unique_rows(done.edges_sorted, len(done.vertices))
    assert not has_scan_table(done, edges[use == 1])
    under = done.vertices[done.vertices[:, 2] < 0.05]
    assert np.ptp(under[:, 0]) > 8  # the opening was 9 mm wide: it stands on a face, not on a bulge


def test_a_bare_sheet_gets_a_back():
    sheet = trimesh.creation.box((80, 60, 1)).subdivide_to_size(3)
    sheet.update_faces(sheet.triangles_center[:, 2] > 0.499)
    sheet.remove_unreferenced_vertices()
    done, receipt = run_action(sheet, "make_printable")
    assert done.is_watertight
    assert "2 mm thick" in receipt
    assert done.volume == pytest.approx(80 * 60 * 2, rel=0.05)


def test_a_good_model_is_left_alone():
    box = trimesh.creation.box((20, 20, 20))
    box.apply_translation((0, 0, 10))
    done, receipt = run_action(box, "make_printable")
    assert receipt == "Nothing needed fixing"
    assert np.allclose(np.sort(done.vertices, axis=0), np.sort(box.vertices, axis=0))


@pytest.mark.parametrize("jagged", [0.0, 0.3])
def test_a_patch_carries_on_the_curve(jagged):
    broken = with_hole(ball(), (0, 0, 30), 9, jagged)
    done = fill_all(broken)
    assert done.is_watertight
    assert len(repair.self_intersecting_faces(done)) == 0
    top = done.vertices[done.vertices[:, 2] > 20]
    assert np.abs(np.linalg.norm(top, axis=1) - 30).max() < 0.1


def test_a_patch_leaves_the_rest_of_the_scan_exactly_as_it_was():
    broken = with_hole(ball(), (0, 0, 30), 9)
    done = fill_all(broken)
    assert np.array_equal(done.vertices[: len(broken.vertices)], broken.vertices)
    assert np.array_equal(done.faces[: len(broken.faces)], broken.faces)


def test_a_cut_end_gets_a_flat_lid_not_a_bulge():
    broken = tube()
    low = broken.vertices[:, 2].min()
    done = fill_all(broken)
    assert done.is_watertight
    assert done.vertices[:, 2].min() == pytest.approx(low, abs=0.05)


def test_only_the_chosen_hole_is_filled():
    broken = with_hole(with_hole(ball(), (0, 0, 30), 9), (30, 0, 0), 5)
    big, small = repair._hole_info(broken)
    done = repair.fill_holes(broken, [big, repair.replace(small, fill=False)])
    left = repair._hole_info(done)
    assert [h.edges for h in left] == [small.edges]


def test_fill_picked_holes_fills_those_and_no_other():
    broken = with_hole(with_hole(ball(), (0, 0, 30), 9), (30, 0, 0), 5)
    holes, rims = repair.hole_rims(broken)
    assert [len(r) for r in rims] == [h.edges for h in holes]
    spot = broken.vertices[holes[1].corner]
    done, receipt = run_action(broken, "fill_picked", {"points": [spot.tolist()]})
    assert [h.edges for h in repair._hole_info(done)] == [holes[0].edges]
    assert "Filled 1 hole" in receipt and "left 1 open" in receipt
    with pytest.raises(ActionError):
        run_action(broken, "fill_picked", {"points": [[0, 0, 0]]})


def test_a_ring_that_is_not_a_hole_is_refused():
    whole = ball()
    with pytest.raises(HoleError):
        patch_hole(whole.vertices, whole.faces, whole.faces[0])


def test_cutting_finer_keeps_a_closed_model_closed():
    box = trimesh.creation.box((80, 60, 1))
    points, faces = split_long_edges(box.vertices, box.faces, 2.0)
    fine = trimesh.Trimesh(points, faces, process=False)
    assert fine.is_watertight and fine.is_winding_consistent
    assert fine.volume == pytest.approx(box.volume)
    assert fine.edges_unique_length.max() <= 2.0


def test_a_long_thin_rod_cannot_fill_the_memory():
    # The library's own cutter made 50 million triangles of this one.
    rod = trimesh.creation.cylinder(1, 300, sections=200)
    with pytest.raises(TooFine):
        split_long_edges(rod.vertices, rod.faces, 1.0)
    pieces = small_pieces(rod.triangles, 1.0)
    assert len(pieces) < 500_000
    area = np.linalg.norm(np.cross(pieces[:, 1] - pieces[:, 0], pieces[:, 2] - pieces[:, 0]), axis=1).sum() / 2
    assert area == pytest.approx(rod.area)


@pytest.mark.parametrize("value, text", [(0, "0"), (0.05, "0.05"), (12.3456, "12.35"), (330412.7, "330,413"), (1000, "1000"), (-5.5, "-5.5")])
def test_numbers_are_written_plainly(value, text):
    assert plain(value) == text


def test_loose_table_under_a_flat_object_goes():
    ring = trimesh.creation.torus(30, 3)
    sheet = trimesh.creation.box((110, 110, 0.01)).subdivide_to_size(5)
    sheet.update_faces(sheet.triangles_center[:, 2] > 0.004)
    sheet.apply_translation((0, 0, ring.bounds[0][2] - 0.05))
    done, receipt = run_action(trimesh.util.concatenate([ring, sheet]), "make_printable")
    assert "loose flat sheet" in receipt
    assert done.is_watertight
    assert np.allclose(done.extents, ring.extents, atol=0.01)


def test_heavy_smoothing_does_not_crush_a_coarse_model():
    post = trimesh.creation.cylinder(2, 60, sections=10)
    try:
        done, _ = run_action(post, "smooth_scan", {"strength": "heavy"})
    except ActionError:
        return  # saying no is fine; crushing it is not
    assert np.all(done.extents > 0.9 * post.extents)


def test_a_flat_triangle_is_taken_out_without_opening_the_model():
    box = trimesh.creation.box((10, 10, 10))
    points, faces = np.asarray(box.vertices), np.asarray(box.faces)
    a, b, c = faces[0]
    middle = len(points)  # a corner in the middle of an edge, with a flat triangle closing the gap
    points = np.vstack([points, (points[a] + points[b]) / 2])
    faces = np.vstack([[[a, middle, c], [middle, b, c], [a, b, middle]], faces[1:]])
    broken = trimesh.Trimesh(points, faces, process=False)
    assert broken.is_watertight and (broken.area_faces <= 1e-12).sum() == 1
    done = repair._collapse_slivers(broken)
    assert done.is_watertight and (done.area_faces <= 1e-12).sum() == 0
    assert done.volume == pytest.approx(1000)


def test_a_hole_right_through_a_part_on_a_table_stays_a_hole():
    from .test_cad_file import on_a_table
    from .test_rebuild import stepped_block

    part = stepped_block()
    done, receipt = run_action(on_a_table(part), "make_printable")
    assert "took off the scan table" in receipt
    assert done.is_watertight
    assert done.euler_number == part.euler_number  # as many holes through it as before
    assert done.is_winding_consistent and done.volume > 0
    assert done.extents[2] == pytest.approx(21.5, abs=0.1)  # the table hid the lowest 0.5 mm; the cut costs nothing

"""Faults an independent audit found in December 2026, each kept fixed by a test."""

import threading

import numpy as np
import pytest
import trimesh

from meshright import analysis, cad_file, document, repair
from meshright.actions import run_action
from meshright.cad import CadError
from meshright.document import Document
from meshright.finer import split_long_edges


def fine(mesh, size):
    points, faces = split_long_edges(mesh.vertices, mesh.faces, size)
    return trimesh.Trimesh(points, faces, process=False)


def without(mesh, spot, radius):
    """The mesh with a hole round a spot."""
    out = mesh.copy()
    out.update_faces(np.linalg.norm(mesh.triangles_center - spot, axis=1) > radius)
    out.remove_unreferenced_vertices()
    return out


def lathe(profile, sides=64):
    return trimesh.creation.revolve(np.asarray(profile, dtype=float), sections=sides)


def hollow_box():
    outer, inner = trimesh.creation.box([60, 60, 60]), trimesh.creation.box([50, 50, 50])
    inner.invert()
    return fine(trimesh.util.concatenate([outer, inner]), 5)


@pytest.mark.parametrize("scanned", [False, True])
def test_a_hollow_model_stays_hollow(scanned):
    model = hollow_box()
    if scanned:
        model = without(model, [30, 0, 0], 6)
    done, _ = run_action(model, "make_printable")
    assert done.is_watertight
    assert done.volume == pytest.approx(60**3 - 50**3, rel=0.01)


def test_a_hollow_model_saved_inside_out_is_turned_round_and_stays_hollow():
    model = hollow_box()
    model.invert()
    done = repair.fix_normals(model)
    assert done.volume == pytest.approx(60**3 - 50**3, rel=0.01)


def test_a_loose_part_that_faces_the_wrong_way_is_still_turned():
    good, bad = trimesh.creation.box([20, 20, 20]), trimesh.creation.box([20, 20, 20])
    bad.invert()
    bad.apply_translation([50, 0, 0])
    assert repair.fix_normals(trimesh.util.concatenate([good, bad])).volume == pytest.approx(16000)


def test_a_wide_brim_can_be_kept():
    hat = fine(lathe([[80, 0], [40, 0.5], [40, 45], [30, 60], [0, 60]]), 6)
    assert analysis.has_scan_table(hat, repair._open_edges(hat))  # looks like a table, so the page asks
    kept, said = run_action(hat, "make_printable", {"keep_flat": True})
    assert "scan table" not in said
    assert kept.is_watertight
    assert np.allclose(kept.extents[:2], 160, atol=1)


def test_a_separate_thin_plate_with_a_gap_is_not_taken_for_a_bit_of_table():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=20)
    plate = fine(trimesh.creation.box([60, 30, 1]), 3)
    plate.apply_translation([0, 50, 0])
    plate = without(plate, [0, 50, 0.5], 3)
    done, said = run_action(trimesh.util.concatenate([ball, plate]), "make_printable")
    assert "flat sheet" not in said
    assert done.is_watertight and done.extents[1] == pytest.approx(85, abs=0.5)


def test_a_thin_walled_vase_with_a_small_hole_is_repaired():
    vase = fine(lathe([[0, 0], [40, 0], [40, 100], [39.2, 100], [39.2, 0.8], [0, 0.8]]), 8)
    done, said = run_action(without(vase, [40, 0, 50], 5), "make_printable")
    assert "back" not in said
    assert done.is_watertight and np.allclose(done.extents, [80, 80, 100], atol=0.5)


def test_a_late_check_is_never_kept_for_another_model(monkeypatch):
    monkeypatch.setattr(document, "MAX_UNDO_STEPS", 2)
    monkeypatch.setattr(analysis, "QUICK_CROSSING_TRIANGLES", 10)
    ball = trimesh.creation.icosphere(subdivisions=4, radius=10)
    points = ball.vertices.copy()
    points[0] *= -1.6
    doc = Document("x", trimesh.Trimesh(points, ball.faces, process=False))
    for _ in range(3):
        doc.apply("place_on_bed")
    real, started, go_on = analysis.find_crossing_faces, threading.Event(), threading.Event()

    def slow(mesh):
        started.set()
        go_on.wait(20)
        return real(mesh)

    monkeypatch.setattr(analysis, "find_crossing_faces", slow)
    late = threading.Thread(target=doc.finish_crossing)
    late.start()
    assert started.wait(20)
    doc.apply("reduce_detail", {"triangles": 1000})  # the checked model drops out of the history
    for _ in range(3):
        doc.apply("place_on_bed")
    go_on.set()
    late.join(20)
    monkeypatch.setattr(analysis, "find_crossing_faces", real)
    assert doc.crossing_so_far() is analysis.LATER
    doc.finish_crossing()
    assert len(doc.crossing_so_far()) == len(real(doc.mesh))


def test_a_flat_sheet_gets_a_plain_answer_from_save_as_step():
    sheet = trimesh.creation.box([50, 50, 0.001])
    with pytest.raises(CadError, match="flat sheet"):
        cad_file.make(sheet)


def test_many_flat_triangles_are_swept_quickly_and_leave_it_closed():
    ball = trimesh.creation.icosphere(subdivisions=5, radius=50)
    points, faces, extra, middles = np.asarray(ball.vertices), np.asarray(ball.faces).copy(), [], []
    for k, f in enumerate(range(0, len(faces), 60)):  # cut one side of an edge only: a needle closes the gap
        a, b, c = faces[f]
        mid = len(points) + k
        middles.append((points[a] + points[b]) / 2)
        faces[f] = (a, mid, c)
        extra += [(mid, b, c), (a, b, mid)]
    needles = trimesh.Trimesh(np.vstack([points, middles]), np.vstack([faces, extra]), process=False)
    assert needles.is_watertight and (needles.area_faces < 1e-9).sum() == len(middles)
    done = repair._collapse_slivers(needles)
    assert done.is_watertight and done.is_winding_consistent
    assert not (done.area_faces < 1e-9).any()


def test_even_out_triangles_keeps_the_material_of_a_part_with_thin_walls():
    tube = lathe([[20, 0], [20, 60], [19, 60], [19, 0], [20, 0]])
    tube.merge_vertices()
    assert tube.is_watertight
    done, _ = run_action(tube, "remesh", {"target_triangles": 5000, "smooth": True})
    assert done.is_watertight
    assert abs(done.volume) == pytest.approx(abs(tube.volume), rel=0.1)


def test_half_a_file_gets_a_plain_answer(tmp_path, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("Only three-dimensional arrays are supported.")

    monkeypatch.setattr(analysis, "_load_mesh", broken)
    with pytest.raises(analysis.MeshLoadError, match="damaged"):
        analysis.load_mesh(tmp_path / "half.ply")


def test_a_repair_that_cannot_be_done_says_why():
    from meshright.actions import ActionError

    with pytest.raises(ActionError, match="already closed"):
        run_action(trimesh.creation.box([10, 10, 10]), "thicken", {"thickness_mm": 2})


def test_a_model_with_triangles_facing_the_wrong_way_is_not_called_ready():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    ball.apply_translation([0, 0, 20])
    faces = ball.faces.copy()
    faces[:60] = faces[:60][:, ::-1]
    report = analysis.analyze(trimesh.Trimesh(ball.vertices, faces, process=False)).to_dict()
    assert "inconsistent_winding" in [i["code"] for i in report["issues"]]
    assert not report["verdict"].startswith("Ready")


def test_turning_triangles_outwards_agrees_with_the_slow_way():
    rng = np.random.default_rng(1)
    for _ in range(6):
        parts = [trimesh.creation.torus(8, 2), trimesh.creation.icosphere(subdivisions=2, radius=5), trimesh.creation.box([5, 6, 7])]
        for k, part in enumerate(parts):
            part.apply_translation([40 * k, 0, 0])
        model = trimesh.util.concatenate(parts)
        faces, turned = model.faces.copy(), rng.random(len(model.faces)) < rng.random()
        faces[turned] = faces[turned][:, ::-1]
        ours = trimesh.Trimesh(model.vertices, faces, process=False)
        repair.face_outwards(ours)
        assert ours.is_winding_consistent
        assert ours.volume == pytest.approx(model.volume)

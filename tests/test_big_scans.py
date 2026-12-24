"""Big scans: holes are patched locally, nothing is skipped silently, and the
app shows the model before its slowest check is done."""

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from meshright import analysis, repair, server
from meshright.document import Document


def scan_with_holes(holes: int = 12, detail: int = 5, seed: int = 1) -> trimesh.Trimesh:
    rng = np.random.default_rng(seed)
    ball = trimesh.creation.icosphere(subdivisions=detail, radius=20)
    ball.vertices += rng.normal(0, 0.02, ball.vertices.shape)
    keep = np.ones(len(ball.faces), dtype=bool)
    for _ in range(holes):
        middle = ball.triangles_center[rng.integers(len(ball.faces))]
        keep &= np.linalg.norm(ball.triangles_center - middle, axis=1) > rng.uniform(0.6, 4)
    ball.update_faces(keep)
    ball.remove_unreferenced_vertices()
    return ball


def close_all(mesh):
    return [repair.replace(h, fill=True, reason="") for h in repair._hole_info(mesh)]


@pytest.mark.parametrize("seed", range(1, 7))
def test_patching_holes_locally_closes_the_scan_and_leaves_the_rest_alone(seed):
    scan = scan_with_holes(seed=seed)
    filled = repair._fill_locally(scan, close_all(scan))
    assert filled is not None and filled.is_watertight and filled.is_winding_consistent
    before = {tuple(p) for p in scan.vertices}
    after = {tuple(p) for p in filled.vertices}
    assert len(before - after) <= 6  # only corners where two holes met may go
    assert filled.volume == pytest.approx(4 / 3 * np.pi * 20**3, rel=0.01)


def test_local_patching_matches_the_whole_model_way(monkeypatch):
    scan = scan_with_holes(holes=3, seed=3)
    monkeypatch.setattr(repair, "LOCAL_FILL_ABOVE", 0)
    local = repair.fill_holes(scan, close_all(scan))
    monkeypatch.setattr(repair, "LOCAL_FILL_ABOVE", 10**9)
    whole = repair.fill_holes(scan, close_all(scan))
    assert local.is_watertight and whole.is_watertight
    assert local.volume == pytest.approx(whole.volume, rel=1e-6)
    assert repair.surface_change(whole, local) < 0.01


def test_an_opening_that_must_stay_open_stays_open():
    scan = scan_with_holes(holes=4, seed=5)
    scan.update_faces(scan.triangles_center[:, 2] > -2)
    scan.remove_unreferenced_vertices()
    holes = repair._hole_info(scan)
    big = max(holes, key=lambda h: h.across_mm)
    assert big.edges > 50
    holes = [repair.replace(h, fill=h is not big) for h in holes]
    filled = repair._fill_locally(scan, holes_to_fill := [h for h in holes if h.fill])
    assert holes_to_fill and filled is not None
    left = repair._hole_info(filled)
    assert [h.edges for h in left] == [big.edges]


def test_tangled_scans_go_to_the_whole_model_repair():
    scan = scan_with_holes(holes=2)
    rim = repair._hole_info(scan)[0].corner
    beside = np.flatnonzero((scan.faces == rim).any(axis=1))[:1]
    extra = np.vstack([scan.faces, scan.faces[beside]])
    tangled = trimesh.Trimesh(scan.vertices, extra, process=False)
    assert repair._fill_locally(tangled, close_all(tangled)) is None


def folded_ball() -> trimesh.Trimesh:
    ball = trimesh.creation.icosphere(subdivisions=4, radius=20)
    ball.vertices[0] = -ball.vertices[0] * 1.2  # one corner pulled through the far side
    return ball


def test_a_skipped_check_never_scores_full_marks(monkeypatch):
    ball = trimesh.creation.box((20, 20, 20))
    ball.apply_translation(-ball.bounds[0])
    assert analysis.analyze(ball).verdict == "Ready to print"
    monkeypatch.setattr(analysis, "MAX_CROSSING_CHECK_TRIANGLES", 10)
    skipped = analysis.analyze(ball)
    assert skipped.score < 100 and "not fully checked" in skipped.verdict


def test_the_app_shows_a_big_scan_first_and_finishes_the_check_after(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis, "QUICK_CROSSING_TRIANGLES", 10)
    client = TestClient(server.app, base_url="http://127.0.0.1")
    path = tmp_path / "folded.stl"
    folded_ball().export(path)
    with path.open("rb") as handle:
        first = client.post("/api/open", files={"file": ("folded.stl", handle)}).json()
    assert first["checking"] and "crossing_checking" in [i["code"] for i in first["issues"]]
    assert first["verdict"] != "Ready to print"
    url = f"/api/doc/{first['doc_id']}/state"
    assert client.get(url).json()["checking"]  # asking again does not wait either
    full = client.get(url, params={"full": True}).json()
    codes = [i["code"] for i in full["issues"]]
    assert not full["checking"] and "self_intersections" in codes and "crossing_checking" not in codes
    assert not client.get(url).json()["checking"]  # and the answer is kept


def test_moving_a_model_keeps_the_finished_check(monkeypatch):
    doc = Document(name="a", original=folded_ball())
    found = doc.crossing()
    assert len(found)
    doc.apply("move", {"x": 5, "y": 0, "z": 0})
    monkeypatch.setattr(analysis, "find_crossing_faces", lambda mesh: pytest.fail("worked out twice"))
    assert doc.crossing() is found
    doc.revert()
    assert doc.crossing() is found


def test_joining_stl_corners_gives_the_same_mesh_as_before(tmp_path):
    path = tmp_path / "scan.stl"
    scan_with_holes(holes=3).export(path)
    loaded = trimesh.load(path, process=False)
    vertices, faces = analysis._join_corners(np.asarray(loaded.vertices), np.asarray(loaded.faces))
    assert len(vertices) < len(loaded.vertices) / 4
    assert np.array_equal(vertices[faces], loaded.vertices[loaded.faces])
    plain = trimesh.Trimesh(loaded.vertices, loaded.faces, process=True)
    quick = analysis.load_mesh(path)
    assert np.array_equal(plain.vertices, quick.vertices) and np.array_equal(plain.faces, quick.faces)


def test_unchanged_surfaces_measure_as_unchanged():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=20)
    plate = trimesh.creation.box((80, 60, 3))  # few, very long triangles
    for mesh in (ball, plate):
        assert repair.surface_change(mesh, mesh) < 1e-6
        moved = mesh.copy()
        moved.apply_translation((0, 0, 0.3))
        assert repair.surface_change(mesh, moved) == pytest.approx(0.3, abs=0.01)

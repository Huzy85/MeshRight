"""Faults the third December audit found, each kept from coming back."""

import numpy as np
import pytest
import trimesh

from meshright import cad_file, intersections, ready, repair
from meshright.actions import run_action
from meshright.finer import split_long_edges

from .test_audit_fixes_dec2 import hollow_box, spiked_hollow_box


def cut(shape, *tools):
    return trimesh.boolean.difference([shape, *tools], engine="manifold")


def rod(radius, low, high, x=0.0, y=0.0):
    out = trimesh.creation.cylinder(radius=radius, height=high - low, sections=64)
    out.apply_translation([x, y, (low + high) / 2])
    return out


def scanned(mesh, count=6000):
    v, f = split_long_edges(mesh.vertices, mesh.faces, 5)
    return repair.even_triangles(trimesh.Trimesh(v, f, process=True), count)


def keep(mesh, which):
    out = mesh.copy()
    out.update_faces(which)
    out.remove_unreferenced_vertices()
    return out


@pytest.mark.parametrize("wave", [0, 2])
def test_a_vase_with_a_ragged_missing_rim_stays_open(wave):
    vase = scanned(cut(rod(25, 0, 80), rod(22, 4, 90)))
    c = vase.triangles_center
    ragged = keep(vase, c[:, 2] < 76 + wave * np.sin(5 * np.arctan2(c[:, 1], c[:, 0])))
    result, _ = ready.make_printable(ragged)
    assert result.is_watertight and result.volume == pytest.approx(vase.volume, rel=0.06)
    assert result.extents[2] < 81


def test_a_rim_missing_in_places_is_levelled_and_the_vase_stays_open():
    vase = scanned(cut(rod(25, 0, 80), rod(22, 4, 90)))
    c = vase.triangles_center
    gaps = (c[:, 2] > 79) & (np.sin(6 * np.arctan2(c[:, 1], c[:, 0])) > 0)
    result, _ = ready.make_printable(keep(vase, ~gaps))
    assert result.is_watertight and result.volume == pytest.approx(vase.volume, rel=0.06)
    assert result.extents[2] < 82


@pytest.mark.parametrize("height", [1, 3])
def test_a_ring_cut_unevenly_keeps_its_bore(height):
    ring = scanned(cut(rod(30, 0, 12), rod(22, -5, 20)))
    result, _ = ready.make_printable(keep(ring, ring.triangles_center[:, 2] > height))
    assert result.is_watertight and result.euler_number == 0


@pytest.mark.parametrize("fillet", [1, 8])
def test_a_rounded_bottom_edge_still_gets_a_flat_base(fillet):
    turn = np.linspace(0, np.pi / 2, 8)
    side = [(30 - fillet + fillet * np.sin(t), fillet - fillet * np.cos(t)) for t in turn]
    side += [(30, z) for z in np.linspace(fillet, 80, 30)[1:]] + [(r, 80) for r in np.linspace(30, 0, 12)[1:]]
    part = trimesh.creation.revolve(side, sections=64)
    part.merge_vertices()
    part.update_faces(part.nondegenerate_faces())
    result, _ = ready.make_printable(part)
    assert result.is_watertight and result.extents[2] == pytest.approx(80, abs=0.1)


def test_a_hole_in_a_ball_is_still_closed_with_a_curve():
    ball = trimesh.creation.icosphere(subdivisions=5, radius=30)
    result, _ = ready.make_printable(keep(ball, ball.triangles_center[:, 2] < 26))
    assert result.extents[2] == pytest.approx(60, abs=0.6)


def test_an_inside_wall_that_sticks_out_a_little_is_still_an_inside_wall():
    outer, inner = trimesh.creation.box([60, 60, 60]), trimesh.creation.box([50, 50, 50])
    inner.vertices[inner.vertices[:, 2] > 0, 2] = 30.2
    inner.invert()
    model = trimesh.util.concatenate([outer, inner])
    assert repair.fix_normals(model).volume == pytest.approx(model.volume)


def test_step_does_not_call_a_lost_engraving_reliable():
    plate, groove = trimesh.creation.box([200, 140, 10]), trimesh.creation.box([80, 2, 1.6])
    groove.apply_translation([0, 0, 5])
    assert cad_file.make(cut(plate, groove))["verdict"] != "reliable"


def test_make_solid_says_when_it_fills_a_hollow():
    _, note = run_action(spiked_hollow_box(), "make_solid", {"detail_mm": 1.0})
    assert "hollow inside was filled" in note
    _, note = run_action(trimesh.creation.box([20] * 3), "make_solid", {})
    assert "hollow" not in note
    assert hollow_box().volume > 0


def test_a_back_leaves_round_holes_open():
    disc = trimesh.creation.annulus(r_min=5, r_max=40, height=1, sections=64)
    v, f = split_long_edges(disc.vertices, disc.faces, 3)
    disc = trimesh.Trimesh(v, f, process=True)
    sheet = keep(disc, disc.face_normals[:, 2] > 0.9)
    result, note = ready.make_printable(sheet)
    assert result.euler_number == 0 and "a back" in note


def test_crossings_are_found_when_triangle_sizes_differ_a_lot():
    rng = np.random.default_rng(1)
    size = 10 ** rng.uniform(-3, 1, 900)
    tri = rng.uniform(0, 6, (900, 1, 3)) + rng.normal(size=(900, 3, 3)) * size[:, None, None]
    faces = np.arange(2700).reshape(-1, 3)
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    span = float((hi.max(axis=0) - lo.min(axis=0)).max())
    a, b = intersections._pairs_by_size(tri, faces, lo, hi, (hi - lo).max(axis=1), span)
    i, j = np.triu_indices(900, 1)
    near = (np.maximum(lo[i], lo[j]) <= np.minimum(hi[i], hi[j]) + 1e-9 * span).all(axis=1)
    i, j = i[near], j[near]
    clear = intersections._apart(tri[i], tri[j]) | intersections._apart(tri[j], tri[i])
    assert len(a) and len(set(zip(a, b))) == len(a)
    assert set(zip(a, b)) == set(zip(i[~clear], j[~clear]))


def test_a_few_big_triangles_among_many_tiny_ones_stay_quick_and_small():
    import tracemalloc

    dust = trimesh.creation.icosphere(subdivisions=5, radius=0.01)
    model = trimesh.util.concatenate([dust, trimesh.creation.box([40, 40, 40])])
    tracemalloc.start()
    pairs = intersections.crossing_pairs(model.vertices, model.faces)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(pairs) == 0 and peak < 2.5e9


@pytest.mark.parametrize("fmt", ["stl", "ply"])
def test_a_saved_file_is_still_closed_when_corners_nearly_touch(fmt, tmp_path, monkeypatch):
    import io

    from fastapi.testclient import TestClient

    from meshright import document
    from meshright.server import app

    part = trimesh.creation.icosphere(subdivisions=2, radius=20)
    a, b = part.edges_unique[0]
    part.apply_translation([300, 0, 0])
    part.vertices[b] = part.vertices[a] + [1e-7, 0, 0]  # further apart than nothing, closer than the file can say
    client = TestClient(app, base_url="http://127.0.0.1")
    path = tmp_path / "part.stl"
    trimesh.creation.box([9, 9, 9]).export(path)
    with path.open("rb") as handle:
        doc = client.post("/api/open", files={"file": ("part.stl", handle)}).json()["doc_id"]
    monkeypatch.setattr(document.Document, "snapshot", lambda self: part)
    data = client.get(f"/api/doc/{doc}/export", params={"format": fmt}).content
    assert trimesh.load(io.BytesIO(data), file_type=fmt, process=True).is_watertight


@pytest.mark.parametrize("name", ["repair_wound", "smooth_scan", "remove_spikes", "scan_to_print"])
def test_corners_that_nearly_touch_do_not_open_a_closed_model(name):
    from meshright.actions import REGISTRY

    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    a, b = ball.edges_unique[0]
    ball.vertices[b] = ball.vertices[a] + [1e-9, 0, 0]
    ball = trimesh.Trimesh(ball.vertices, ball.faces, process=False)
    assert name in REGISTRY and ball.is_watertight
    result, _ = run_action(ball, name, {})
    assert result.is_watertight


def test_repair_wound_leaves_a_closed_model_whose_walls_touch_alone():
    one, other = trimesh.creation.box([10, 10, 10]), trimesh.creation.box([10, 10, 10])
    other.apply_translation([10, 10, 0])  # they touch along one edge
    model = trimesh.util.concatenate([one, other])
    assert model.is_watertight
    result, _ = run_action(model, "repair_wound", {})
    assert result.is_watertight


def test_tidy_folds_a_zero_area_triangle_away_and_keeps_the_model_closed():
    box = trimesh.creation.box([10, 10, 10])
    a, b, c = box.faces[0]
    other = next(i for i in range(1, 12) if {a, b} <= set(box.faces[i]))
    d = next(v for v in box.faces[other] if v not in (a, b))
    new = len(box.vertices)
    flat = [[a, new, c], [new, b, c], [a, b, new], [b, a, d]]  # the third has its corners in a line
    points = np.vstack([box.vertices, (box.vertices[a] + box.vertices[b]) / 2])
    faces = np.vstack([np.delete(box.faces, [0, other], axis=0), flat])
    model = trimesh.Trimesh(points, faces, process=False)
    assert model.is_watertight and model.area_faces.min() < 1e-12
    result = repair.tidy(model)
    assert result.is_watertight and result.area_faces.min() > 1e-9
    assert result.volume == pytest.approx(1000)


def test_make_solid_on_a_fuzzy_shape_is_closed_and_untangled(monkeypatch):
    monkeypatch.setattr(repair, "COMFORTABLE_TRIANGLES", 30_000)
    ball = trimesh.creation.icosphere(subdivisions=5, radius=30)
    ball.vertices += np.random.default_rng(3).normal(0, 0.8, ball.vertices.shape)
    result, _ = repair.make_solid(ball)
    assert result.is_watertight and len(repair.self_intersecting_faces(result)) == 0
    assert repair._survives_stl(result)


def test_an_empty_set_of_triangles_has_no_rim():
    edges, sound = repair._rim_edges(np.zeros((0, 3), dtype=np.int64), 1)
    assert len(edges) == 0 and sound


def test_the_overlap_of_two_parts_that_only_touch_is_refused():
    from meshright.combine import combine

    box, beside = trimesh.creation.box([10, 10, 10]), np.eye(4)
    beside[0, 3] = 10
    with pytest.raises(ValueError, match="nothing overlaps"):
        combine(box, box, "part.stl", beside, "overlap")
    assert "do not touch" not in combine(box, box, "part.stl", beside, "join")[1]
    beside[0, 3] = 12
    assert "do not touch" in combine(box, box, "part.stl", beside, "join")[1]
    beside[0, 3] = 9
    assert combine(box, box, "part.stl", beside, "overlap")[0].volume == pytest.approx(100, rel=1e-3)


def test_a_model_without_thickness_is_never_ready():
    from meshright import analysis

    flat = trimesh.creation.box([10, 10, 10])
    flat.vertices[:, 2] = 0
    skin = trimesh.creation.icosphere(subdivisions=2, radius=10)
    skin = trimesh.util.concatenate([skin, trimesh.Trimesh(skin.vertices, skin.faces[:, ::-1])])
    for model in (flat, skin):
        assert analysis.analyze(model).score < 60


def test_a_flat_bottom_whose_middle_rounds_below_the_lowest_point():
    from meshright.actions import _table_height
    from meshright.finer import split_long_edges

    v, f = split_long_edges(*(lambda b: (b.vertices, b.faces))(trimesh.creation.box([40, 40, 40])), 5)
    tried = 0
    for z in np.random.default_rng(0).uniform(-9000, 9000, 60):
        model = trimesh.Trimesh(v + [0, 0, z], f, process=False)
        tried += bool((model.triangles_center[:, 2] < model.bounds[0][2]).any())
        _table_height(model)
    assert tried  # some of them did round down


def test_even_out_refuses_a_surface_that_cannot_be_merged(monkeypatch):
    from meshright import actions

    monkeypatch.setattr(actions, "_same_body", lambda *_: False)  # the first way does not work out
    monkeypatch.setattr(actions, "_can_be_merged", lambda *_: False)
    ball = trimesh.creation.icosphere(subdivisions=5, radius=20)
    monkeypatch.setattr(actions, "split_long_edges", lambda v, f, *_, **__: (v, np.tile(f, (20, 1))))
    with pytest.raises(actions.ActionError, match="too tangled"):
        run_action(ball, "remesh", {"target_triangles": 5000})
    monkeypatch.undo()
    fine = trimesh.creation.icosphere(subdivisions=6, radius=20)
    assert actions._can_be_merged(np.asarray(fine.vertices), np.asarray(fine.faces))


def test_even_out_does_not_shrink_an_open_model():
    from meshright import actions

    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    ball = keep(ball, ball.triangles_center[:, 2] < 15)
    smaller = ball.copy()
    smaller.apply_scale(0.85)
    assert actions._same_body(ball, ball.copy()) and not actions._same_body(ball, smaller)
    result, _ = run_action(ball, "remesh", {"target_triangles": 20_000})
    assert np.allclose(result.extents, ball.extents, rtol=0.02)


def test_even_out_manages_a_big_request_on_a_model_with_few_triangles():
    coarse = trimesh.creation.icosphere(subdivisions=2, radius=30)
    coarse.vertices *= [1, 0.5, 1.4]
    assert 40_000 < len(repair.even_triangles(coarse, 50_000).faces) < 60_000

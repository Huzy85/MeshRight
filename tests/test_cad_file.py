"""Save for CAD: one button from a scan to a STEP file, on a copy, with an honest answer."""

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from meshright import cad_file, rebuild
from meshright.server import app

from .test_cad import plate, tilted
from .test_rebuild import sloped, stepped_block

client = TestClient(app, base_url="http://127.0.0.1")


def replay(recipe) -> trimesh.Trimesh:
    """Build the part from the recipe alone, the way the STEP writer does."""
    import manifold3d as m3

    shape = m3.Manifold()
    for step in recipe["steps"]:
        section = rebuild._section([
            {"points": np.array(one["points"])} if "points" in one else one for one in step["loops"]
        ])
        body = m3.Manifold.extrude(section, step["to"] - step["from"]).translate([0.0, 0.0, step["from"]])
        body = body.transform(rebuild._stand(step["axis"]))
        shape = shape + body if step["op"] == "add" else shape - body
    data = shape.to_mesh()
    return trimesh.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=True)


@pytest.mark.parametrize("part", [plate, stepped_block])
def test_the_recipe_alone_rebuilds_the_same_part(part):
    mesh = part()
    made = cad_file.make(tilted(mesh, 12))
    assert made["verdict"] == "reliable"
    drawn = replay(made["recipe"])
    assert drawn.volume == pytest.approx(made["recipe"]["volume"], rel=1e-4)
    assert drawn.volume == pytest.approx(mesh.volume, rel=0.01)
    assert np.allclose(sorted(drawn.extents), sorted(mesh.extents), atol=0.05)


def test_a_part_with_a_gap_is_closed_on_a_copy_and_the_model_is_untouched():
    mesh = plate()
    mesh.update_faces(np.arange(len(mesh.faces)) > 0)
    before = mesh.faces.copy()
    made = cad_file.make(mesh)
    # What was in the gap is a guess, so the person is asked to look.
    assert made["verdict"] == "partly" and made["recipe"] and "The scan had a gap" in made["text"]
    assert np.array_equal(mesh.faces, before) and not mesh.is_watertight


def test_a_curved_shape_is_refused_in_one_plain_sentence():
    made = cad_file.make(trimesh.creation.icosphere(subdivisions=4, radius=20))
    assert made["verdict"] == "no" and made["recipe"] is None
    assert "too curved" in made["text"] and "STL" in made["text"] and len(made["text"]) < 220


def test_a_part_with_slopes_says_which_way_it_falls_short():
    made = cad_file.make(sloped(both=True))
    assert made["verdict"] == "partly" and made["recipe"]
    assert "does not match" in made["text"] and "mm out" in made["text"]


def on_a_table(part):
    """The part scanned with the table still under it: one open surface."""
    import manifold3d as m3

    from meshright.finer import split_long_edges

    low, high = part.bounds
    middle, wide = (low + high) / 2, (high - low)[:2].max() * 0.8 + 5
    solid = m3.Manifold(m3.Mesh(np.asarray(part.vertices, np.float32), np.asarray(part.faces, np.uint32)))
    slab = m3.Manifold.cube([2 * wide, 2 * wide, 5]).translate([middle[0] - wide, middle[1] - wide, low[2] - 4.5])
    data = (solid + slab).to_mesh()
    points, faces = split_long_edges(data.vert_properties[:, :3], data.tri_verts, 3)
    scene = trimesh.Trimesh(points, faces)
    scene.update_faces(scene.triangles_center[:, 2] > low[2] + 0.49)  # a scanner sees the top of the table only
    scene.remove_unreferenced_vertices()
    return scene


def test_a_scan_table_comes_off_the_copy_by_itself():
    from meshright.analysis import has_scan_table
    from meshright.repair import _open_edges

    part = stepped_block()
    scene = on_a_table(part)
    faces = len(scene.faces)
    assert has_scan_table(scene, _open_edges(scene))
    made = cad_file.make(scene)
    assert made["verdict"] == "partly" and made["score"] >= 90
    assert "taken off as the scan table" in made["text"]
    assert len(scene.faces) == faces  # the open model still has its table
    assert sorted(np.round(replay(made["recipe"]).extents[:2])) == sorted(np.round(part.extents[:2]))


def test_cad_check_and_rebuild_take_a_raw_tilted_scan_with_a_hole():
    from meshright.actions import run_action

    from .test_cad import scan_of_plate

    raw = tilted(scan_of_plate(0.05), 9)
    raw.update_faces(np.arange(len(raw.faces)) > 40)
    raw.remove_unreferenced_vertices()
    assert not raw.is_watertight
    _, said = run_action(raw, "check_for_cad", {})
    assert "Yes, this part can be rebuilt reliably" in said
    done, _ = run_action(raw, "rebuild_for_cad", {})
    assert done.is_watertight and len(done.faces) < 5000


def test_the_app_answers_with_a_recipe_and_leaves_the_model_alone(tmp_path):
    path = tmp_path / "bracket one.stl"
    plate().export(path)
    with path.open("rb") as handle:
        state = client.post("/api/open", files={"file": (path.name, handle)}).json()
    made = client.post(f"/api/doc/{state['doc_id']}/cad-file").json()
    assert made["filename"] == "bracket one-meshright.step" and made["recipe"]["steps"]
    after = client.get(f"/api/doc/{state['doc_id']}/state").json()
    assert after["history"] == state["history"] and after["stats"] == state["stats"]
    assert client.get("/vendor/occt-wasm/occt-wasm.wasm").status_code == 200
    assert client.get("/vendor/occt-wasm/LICENSE_LGPL_21.txt").status_code == 200


def test_a_tiny_part_is_held_to_a_tiny_allowance():
    """A model opened in the wrong units is a few millimetres tall, where 0.3 mm is a lot."""
    big = rebuild.compare(plate(), plate())["allowed"]
    small = plate()
    small.apply_scale(1 / 25.4)
    assert big == pytest.approx(0.375, abs=0.1)
    assert rebuild.compare(small, small)["allowed"] < 0.05


def test_a_vase_is_not_saved_for_cad():
    lines = [[0, 0], [18, 0], [24, 20], [15, 50], [22, 80], [19, 80], [12, 50], [21, 20], [15, 3], [0, 3]]
    vase = trimesh.creation.revolve(np.array(lines, dtype=float), sections=64)
    for scale in (1, 1 / 25.4):
        one = vase.copy()
        one.apply_scale(scale)
        assert cad_file.make(one)["verdict"] != "reliable"

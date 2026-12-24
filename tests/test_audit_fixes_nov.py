"""The four bugs found in the November 2026 audit stay fixed."""

import base64
import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from meshright import actions, colour, project
from meshright.document import Document


def _red_ball():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    rgba = np.full((len(ball.vertices), 4), (200, 30, 30, 255), np.uint8)
    ball.visual = trimesh.visual.ColorVisuals(ball, vertex_colors=rgba)
    return ball, rgba


def _ball_on_a_turntable():
    disc = trimesh.creation.cylinder(radius=60, height=1, sections=64)
    disc.apply_translation((0, 0, 0.5))
    foot = trimesh.creation.cylinder(radius=12, height=6, sections=48)
    foot.apply_translation((0, 0, 4))
    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    ball.apply_translation((0, 0, 26))
    return trimesh.boolean.union([disc, foot, ball], engine="manifold").subdivide_to_size(3.0)


def test_project_keeps_colour(tmp_path):
    ball, rgba = _red_ball()
    doc = Document(name="ball", original=ball)
    target = tmp_path / "ball.meshright"
    project.write(doc, target)
    reopened = project.load(target)
    assert colour.has(reopened.mesh)
    assert np.array_equal(colour.of(reopened.mesh), rgba)


def test_remove_base_stops_at_the_table_and_seals():
    scan = _ball_on_a_turntable()
    assert scan.is_watertight
    out, receipt = actions.run_action(scan, "remove_base", {"margin_mm": 0.5})
    assert out.bounds[0][2] == pytest.approx(1.5, abs=0.05)  # table top is at 1 mm; the foot is kept
    assert out.is_watertight
    assert "sealed" in receipt


def test_remove_base_says_whether_the_bottom_is_sealed():
    scan = _ball_on_a_turntable()
    open_scan = trimesh.Trimesh(scan.vertices, scan.faces[scan.triangles_center[:, 2] > 0.2], process=False)
    out, receipt = actions.run_action(open_scan, "remove_base", {"margin_mm": 0.5})
    # Cut clear of the table, then carried down to it again and closed flat.
    assert out.bounds[0][2] == pytest.approx(1.0, abs=0.05)
    assert out.is_watertight
    assert "sealed flat" in receipt and "open" not in receipt


def test_photo_repair_accepts_a_phone_sized_photo():
    noise = np.random.default_rng(0).integers(0, 255, (3000, 4000, 3), dtype=np.uint8)  # 12 megapixels
    buf = io.BytesIO()
    Image.fromarray(noise).save(buf, format="JPEG", quality=95)
    text = base64.b64encode(buf.getvalue()).decode()
    assert len(text) > 4_000_000  # the old limit turned this photo away
    act = actions.REGISTRY["photo_repair"]
    clean = actions._clean_params(act, {
        "photo_data": text, "pts2d": "1,1,2,2,3,3,4,4", "pts3d": "0,0,0,1,0,0,0,1,0,0,0,1",
    })
    assert clean["photo_data"] == text


def test_photo_repair_refuses_a_huge_image_plainly():
    buf = io.BytesIO()
    Image.new("L", (9000, 8000)).save(buf, format="PNG")  # 72 megapixels, tiny file
    ball = trimesh.creation.icosphere(subdivisions=2, radius=20)
    with pytest.raises(actions.ActionError, match="megapixels"):
        actions.run_action(ball, "photo_repair", {
            "photo_data": base64.b64encode(buf.getvalue()).decode(),
            "pts2d": "1,1,2,2,3,3,4,4", "pts3d": "0,0,0,1,0,0,0,1,0,0,0,1",
        })


@pytest.mark.parametrize("name,params", [("curvature_map", {})])
def test_heat_map_leaves_real_colours_alone(name, params, tmp_path):
    ball, rgba = _red_ball()
    shown, _ = actions.run_action(ball, name, params)
    assert not np.array_equal(colour.of(shown), rgba)  # the viewer shows the map
    assert np.array_equal(colour.of(colour.real(shown)), rgba)  # an export gets the scan's colours
    after, _ = actions.run_action(shown, "move", {"x": 1, "y": 0, "z": 0})
    assert np.array_equal(colour.of(after), rgba)  # and so does the next step
    doc = Document(name="ball", original=ball)
    doc.apply(name, params)
    target = tmp_path / "ball.meshright"
    project.write(doc, target)
    assert np.array_equal(colour.of(project.load(target).mesh), rgba)  # and a saved project


def test_heat_map_on_a_plain_model_exports_plain():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=20)
    shown, _ = actions.run_action(ball, "curvature_map", {})
    assert colour.has(shown)
    assert not colour.has(colour.real(shown))

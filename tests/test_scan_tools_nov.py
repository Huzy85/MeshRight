"""Checks for the scan repair tools and their browser buttons (November 2026)."""

import base64
import io
import re
import sys
from pathlib import Path

import manifold3d
import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from meshright import actions, assistant, document, mate, repair, settings, slicers
from meshright.photo import project_vertices

WEB = Path(actions.__file__).parent / "web"
run = actions.run_action


def ball(level=4):
    return trimesh.creation.icosphere(subdivisions=level, radius=20)


def holed_ball():
    """A ball with a hole on top and a hole on one side."""
    whole = ball()
    centre = whole.triangles_center
    return trimesh.Trimesh(whole.vertices, whole.faces[(centre[:, 2] < 17) & (centre[:, 0] < 17)], process=True)


def snapped_bar():
    """A bar cut in two on a tilted plane, with matching points on the break."""
    bar = trimesh.creation.box((60, 12, 12))
    bar = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(bar.vertices, bar.faces, 1.5), process=True)
    normal = np.array([1, 0.2, 0.1])
    normal /= np.linalg.norm(normal)
    solid = manifold3d.Manifold(manifold3d.Mesh(np.asarray(bar.vertices, np.float32), np.asarray(bar.faces, np.uint32)))

    def half(sign):
        out = solid.trim_by_plane(tuple(sign * normal), float(sign * np.dot(normal, (2, 0, 0)))).to_mesh()
        return trimesh.Trimesh(out.vert_properties[:, :3], out.tri_verts, process=True)

    across = np.cross(normal, [0, 0, 1])
    up = np.cross(normal, across)
    spots = np.array([np.array([2, 0, 0]) + a * across + b * up for a, b in ((4, 3), (-4, 3), (0, -4), (3, -2))])
    return half(1), half(-1), spots


def joined_bar():
    base, piece, spots = snapped_bar()
    move = trimesh.transformations.rotation_matrix(0.7, [0.3, 1, 0.2], [5, 5, 5])
    move[:3, 3] += (30, 20, 10)
    loose = piece.copy()
    loose.apply_transform(move)
    joined, _ = mate.join_piece(base, loose, "tip", trimesh.transform_points(spots, move).tolist(), spots.tolist())
    return joined


def test_fill_holes_gives_a_rounded_patch():
    holed = holed_ball()
    assert len(repair.boundary_loops(holed)) == 2
    out, _ = run(holed, "fill_curved", {})
    assert out.is_watertight
    # A flat lid would stop at 17 mm; a rounded patch bulges out past it.
    assert out.vertices[:, 2].max() > 18.0
    assert out.vertices[:, 0].max() > 18.0


def test_repair_wound_leaves_the_far_side_alone():
    rough = holed_ball()
    rough.vertices = rough.vertices + np.random.default_rng(0).normal(0, 0.15, rough.vertices.shape)
    out, note = run(rough, "repair_wound", {})
    assert len(repair.boundary_loops(out)) == 0
    far = rough.vertices[(rough.vertices[:, 2] < 0) & (rough.vertices[:, 0] < 0)]
    moved, _ = cKDTree(out.vertices).query(far)
    assert moved.max() < 1e-6, note


def test_join_remembers_the_seam_and_polish_stays_on_it():
    joined = joined_bar()
    seam = joined.metadata[actions.SEAM_KEY]
    assert len(seam["points"]) > 0
    out, note = run(joined, "seam_polish", {"detail_mm": 0.3})
    assert "join line only" in note
    assert len(out.vertices) == len(joined.vertices)
    shift = np.linalg.norm(out.vertices - joined.vertices, axis=1)
    far = np.abs(joined.vertices[:, 0] - 2) > 12
    assert shift[far].max() < 1e-9
    assert shift.max() <= 0.3 + 1e-9


def test_polish_says_so_when_the_seam_is_not_known():
    plain = joined_bar()
    plain.metadata.pop(actions.SEAM_KEY)
    _, note = run(plain, "seam_polish", {"detail_mm": 0.5})
    assert "could not polish the seam alone" in note


def test_the_seam_is_forgotten_after_another_step():
    out, _ = run(joined_bar(), "smooth_scan", {})
    assert actions.SEAM_KEY not in out.metadata


def photo_of_ball(holed, count, seed=0, open_side=False):
    """A top-down picture of the ball, plus matching spots on the scan. With
    open_side the picture shows the part really is cut away on one side."""
    width, height, focal = 1200, 900, 1500.0
    turn = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]) @ np.column_stack([turn, [0, 0, 90.0]])
    image = Image.new("RGB", (width, height), (255, 255, 255))
    radius = focal * 20 / np.sqrt(90**2 - 20**2)
    ImageDraw.Draw(image).ellipse([width / 2 - radius, height / 2 - radius, width / 2 + radius, height / 2 + radius], fill=(40, 40, 40))
    if open_side:
        ImageDraw.Draw(image).rectangle([width / 2 + focal * 17 / 90 - 12, 0, width, height], fill=(255, 255, 255))
    data = io.BytesIO()
    image.save(data, "PNG")
    top = holed.vertices[holed.vertices[:, 2] > 5]
    picked = top[np.random.default_rng(seed).choice(len(top), count, replace=False)]
    pixels = project_vertices(picked, camera)
    return {
        "photo_data": base64.b64encode(data.getvalue()).decode(),
        "pts2d": ",".join(f"{x:.1f}" for x in pixels.ravel()),
        "pts3d": ",".join(f"{x:.3f}" for x in picked.ravel()),
    }, pixels


@pytest.mark.parametrize("count", [4, 5, 8])
def test_photo_repair_works_from_four_spots_up(count):
    holed = holed_ball()
    params, _ = photo_of_ball(holed, count)
    out, note = run(holed, "photo_repair", params)
    assert len(repair.boundary_loops(out)) == 0, note
    assert out.vertices[:, 2].max() > 18.0


def test_photo_repair_leaves_an_opening_the_photo_shows_as_open():
    holed = holed_ball()
    params, _ = photo_of_ball(holed, 6, open_side=True)
    out, note = run(holed, "photo_repair", params)
    assert len(repair.boundary_loops(out)) == 1, note
    assert out.vertices[:, 2].max() > 18.0  # the top hole was filled
    assert out.vertices[:, 0].max() < 17.5  # the side opening was left


def test_photo_repair_refuses_spots_that_do_not_match():
    holed = holed_ball()
    params, pixels = photo_of_ball(holed, 5)
    params["pts2d"] = ",".join(f"{x:.1f}" for x in (pixels[::-1] * [1, 0.3]).ravel())
    with pytest.raises(actions.ActionError):
        run(holed, "photo_repair", params)


def uneven_ball():
    coarse = trimesh.creation.icosphere(subdivisions=3, radius=20)
    points, faces = trimesh.remesh.subdivide(coarse.vertices, coarse.faces, face_index=np.flatnonzero(coarse.triangles_center[:, 2] > 0))
    again = trimesh.Trimesh(points, faces, process=False).triangles_center[:, 2] > 2
    points, faces = trimesh.remesh.subdivide(points, faces, face_index=np.flatnonzero(again))
    return trimesh.Trimesh(points, faces, process=True)


def test_remesh_really_evens_out_the_triangles():
    uneven = uneven_ball()
    out, note = run(uneven, "remesh", {"target_triangles": 5000})
    assert repair.edge_spread(out) < repair.edge_spread(uneven) * 0.7, note
    assert out.is_watertight


def test_remesh_keeps_a_thin_plate_closed():
    out, _ = run(trimesh.creation.box((60, 40, 0.8)), "remesh", {"target_triangles": 5000})
    assert out.is_watertight
    assert out.extents[2] == pytest.approx(0.8, abs=0.05)


def test_scan_to_print_lands_on_the_triangle_target():
    disc = trimesh.creation.cylinder(40, 1.0, sections=64)
    disc.apply_translation((0, 0, 0.5))
    thing = trimesh.creation.icosphere(subdivisions=5, radius=20)
    thing.apply_translation((0, 0, 20.5))
    out, note = run(trimesh.util.concatenate([disc, thing]), "scan_to_print", {"target_triangles": 10000})
    assert out.is_watertight, note
    assert len(out.faces) <= 10000 * 1.1


def test_repair_accuracy_measures_true_distance():
    """Works without the optional rtree package, which a normal install lacks."""
    small, big = ball(), ball()
    big.vertices = big.vertices * (21 / 20)
    gap = repair.surface_deviation(big, small)
    assert gap.min() > 0.95 and gap.max() < 1.05
    assert np.allclose(repair.surface_deviation(small, small), 0, atol=1e-6)


def test_undo_memory_counts_colours():
    plain = ball()
    coloured = ball()
    coloured.visual.vertex_colors = np.full((len(coloured.vertices), 4), 200, np.uint8)
    assert document.mesh_bytes(coloured) == document.mesh_bytes(plain) + len(coloured.vertices) * 4


def test_new_printers_are_listed():
    names = {printer.name for printer in settings.PRESETS}
    assert {"Bambu Lab H2S", "Creality K2", "Creality K2 Pro", "Creality K2 Plus"} <= names


@pytest.mark.skipif(sys.platform == "win32", reason="chmod is a no-op on Windows; AppImage executable check is Linux-only")
def test_creality_print_is_found_as_an_appimage_on_linux(tmp_path):
    folder = tmp_path / "Applications"
    folder.mkdir()
    app = folder / "CrealityPrint-7.0.0-x86_64.AppImage"
    app.write_bytes(b"")
    creality = next(s for s in slicers.KNOWN if s.id == "creality")
    assert slicers.locate(creality, platform="linux", env={"PATH": ""}, home=tmp_path) != [str(app)]
    app.chmod(0o755)
    assert slicers.locate(creality, platform="linux", env={"PATH": ""}, home=tmp_path) == [str(app)]


def test_assistant_defaults_are_not_the_old_models():
    models = {entry["model"] for entry in assistant.PROVIDERS.values()}
    assert not models & {"gpt-4.1-mini", "gemini-2.5-flash"}


def test_no_long_dash_or_jargon_in_what_people_read():
    for act in actions.REGISTRY.values():
        text = act.description + " ".join(p.description for p in act.params)
        assert "—" not in text, act.name
        assert "watertight" not in text.lower(), act.name


def test_every_scan_repair_button_runs_a_real_tool():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    script = (WEB / "app.js").read_text(encoding="utf-8")
    buttons = re.findall(r'data-tool="([a-z_]+)"', page)
    assert len(buttons) >= 10
    for name in buttons:
        assert name in actions.REGISTRY, name
    block = script[script.index("const TOOLS = {"):]
    for name, body in re.findall(r"\n  ([a-z_]+): \{\n(.*?)\n  \},", block[: block.index("\n};")], re.S):
        assert name in actions.REGISTRY, name
        fields = re.search(r"fields: \{(.*)\}", body)
        known = {p.name for p in actions.REGISTRY[name].params}
        for field in re.findall(r"([a-z_0-9]+): \{ label:", fields.group(1) if fields else ""):
            assert field in known, f"{name}.{field}"
    for element in ("photo-open", "join-input", "accuracy-input", "extend-start", "tool-dialog", "note-dialog", "photo-dialog"):
        assert f'id="{element}"' in page, element

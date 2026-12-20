"""Freely licensed stand-ins for the private model folder.

The real-model tests were written against a folder of STL files on the
maintainer's NAS (MESHRIGHT_TEST_MODELS). Those files cannot be shared, so a
fresh clone used to skip about a hundred tests. When the folder is not set,
each private model is replaced by a public one of the same kind (a mechanical
part for a part, an organic shape for a sculpt, a scan for a scan), taken
from the trimesh project's test models (MIT licence,
https://github.com/mikedh/trimesh/tree/main/models).

Files are downloaded once into tools/library-cache/ and reused. With no
network the tests skip, as before.
"""
from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import trimesh

CACHE = Path(__file__).parent.parent / "tools" / "library-cache"
BASE = "https://raw.githubusercontent.com/mikedh/trimesh/main/models/"

# private model key -> (public file in the trimesh repo, size of the private
# model in mm). Each stand-in is stretched to the private model's size, so
# tests that expect a part of a given size, or a model that is closed (or
# open) like the original, still make sense.
STAND_INS = {
    "shelf_bracket": ("angle_block.STL", (177.8, 203.2, 25.4)),
    "spool_holder": ("featuretype.STL", (31.8, 41.8, 115.0)),
    "fan_shroud": ("idler_riser.STL", (43.9, 38.4, 28.6)),
    "dragon_head": ("fandisk.obj", (110.7, 125.0, 31.6)),
    "filament_guide": ("idler_riser.STL", (23.8, 34.1, 14.3)),
    "rpi_camera_arm": ("featuretype.STL", (65.8, 78.8, 31.0)),
    "fan_cover": ("octagonal_pocket.stl", (89.6, 61.4, 22.6)),
    "mainframe": ("box.STL", (210.6, 182.7, 17.6)),
    "smok": ("bunny.ply", (62.7, 88.9, 88.6), 2),  # a dense scan: split up to ~260K triangles
    "wall_mount": ("plate_holes.STL", (95.1, 109.3, 25.5)),
    "p_lamp": ("box.STL", (127.4, 165.8, 45.0)),
    "cookie_caddy": ("torus.STL", (74.3, 62.1, 90.0), 1),
    "trophy": ("fandisk.obj", (63.6, 37.5, 70.0)),
    "surface_holder": ("idler_riser.STL", (22.5, 38.8, 37.2)),
}

# Tests that check a feature only the private model has (its own holes, a
# second scan that fits it, a mould-friendly shape). They still run against
# the private folder; without it they skip instead of failing for the wrong
# reason. A third number in STAND_INS splits every triangle into four that
# many times, for tests that need a dense model.
NEEDS_PRIVATE: set[str] = {
    # the two private parts barely touch where they sit; any two stand-ins at
    # the origin overlap, so joining them rightly drops the hidden triangles
    "test_combine_models_bracket_and_holder",
}


def private_folder() -> Path | None:
    value = os.environ.get("MESHRIGHT_TEST_MODELS")
    if value and Path(value).is_dir():
        return Path(value)
    return None


def _current_test() -> str:
    current = os.environ.get("PYTEST_CURRENT_TEST", "")
    return current.split("::")[-1].split(" ")[0].split("[")[0]


def stand_in(key: str) -> trimesh.Trimesh:
    entry = STAND_INS.get(key)
    if entry is None:
        pytest.skip(f"no public stand-in for {key}")
    if _current_test() in NEEDS_PRIVATE:
        pytest.skip("checks a feature only the private model has (set MESHRIGHT_TEST_MODELS)")
    name, size = entry[0], entry[1]
    splits = entry[2] if len(entry) > 2 else 0
    dest = CACHE / name
    if not dest.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(BASE + name, timeout=30) as r:
                data = r.read()
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            pytest.skip(f"could not download public model {name}: {e}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    m = trimesh.load(str(dest), force="mesh")
    assert len(m.faces) > 0
    for _ in range(splits):
        m = m.subdivide()
    return fit(m, size)


def fit(mesh: trimesh.Trimesh, size) -> trimesh.Trimesh:
    """Turn the model so its sides are in the same order (shortest to longest)
    as ``size``, then stretch it to exactly that size, sitting on z = 0."""
    import numpy as np

    target = np.asarray(size, dtype=float)
    order = np.argsort(mesh.extents)  # this model's axes, shortest first
    want = np.argsort(target)  # where the shortest side has to go
    axes = np.empty(3, dtype=int)
    axes[want] = order
    v = np.asarray(mesh.vertices)[:, axes]
    v = (v - v.min(axis=0)) * (target / np.maximum(np.ptp(v, axis=0), 1e-12))
    faces = np.asarray(mesh.faces)
    if np.linalg.det(np.eye(3)[axes]) < 0:  # a swap of two axes mirrors: keep triangles facing out
        faces = faces[:, ::-1]
    return trimesh.Trimesh(v, faces, process=False)


def load(key: str, file_name: str) -> trimesh.Trimesh:
    """The private model when its folder is set, otherwise the public stand-in."""
    folder = private_folder()
    if folder is None:
        return stand_in(key)
    path = folder / file_name
    if not path.exists():
        pytest.skip(f"NAS model missing: {path.name}")
    m = trimesh.load(str(path), force="mesh")
    assert len(m.faces) > 0
    return m

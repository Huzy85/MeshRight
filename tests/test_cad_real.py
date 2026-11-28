"""Prepare for CAD, Measure for CAD and outline drawings on real printed parts.

Uses the folder in MESHRIGHT_TEST_MODELS; skipped when it is not set. The
truth for these parts is not known, so the checks are the ones that must hold
for any part: nothing crashes, the size is kept, drawings read back, and
measuring twice gives the same answer.
"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

from meshright import cad

from .test_cad import area, read_dxf
from .test_real_scans import NAS_MODELS, _nas


@pytest.fixture(scope="module", params=sorted(NAS_MODELS))
def part(request):
    return _nas(request.param)


def test_prepare_keeps_the_size_and_squares_it(part):
    result, done = cad.prepare(part, 10_000)
    assert len(result.faces) <= 10_500
    assert done["after"] == len(result.faces) <= done["before"]
    if done["turned"] < 0.5:  # not turned, so the size along each axis must be what it was
        assert result.extents == pytest.approx(part.extents, rel=0.02, abs=0.3)
    assert result.is_watertight == part.is_watertight
    assert result.bounds[0][2] == pytest.approx(0, abs=1e-6)
    again, twice = cad.prepare(result, 10_000)
    assert twice["turned"] < 0.5  # already square: a second run must not turn it again
    assert np.sort(again.extents) == pytest.approx(np.sort(result.extents), rel=0.02, abs=0.3)


def test_measure_is_sane_and_repeatable(part):
    found = cad.measure(part)
    assert found["size"] == pytest.approx(list(part.extents))
    for r in found["rounds"]:
        assert 0 < r.diameter <= max(part.extents) * 1.01
        assert r.length > 0
    note = cad.describe(found)
    assert "nan" not in note.lower() and "—" not in note
    assert cad.describe(cad.measure(part)) == note


def test_outlines_read_back_from_every_side(part):
    for axis in "xyz":
        for at in (0.15, 0.5, 0.85):
            shape = cad.outline(part, axis, at)
            circles, loops = read_dxf(cad.to_dxf(shape))
            assert len(circles) == shape.circles
            assert len(circles) + len(loops) == len(shape.paths)
            width, height = shape.high - shape.low
            for loop in loops:
                if loop["closed"] and len(loop["points"]) > 2:
                    assert area(loop["points"]) <= width * height * 1.001
            ET.fromstring(cad.to_svg(shape))

"""The app in a real browser: open a model, fix it, undo, save the printer.

These need Playwright and a Chromium build, which the normal test run does not
install, so they skip themselves when either is missing:

    pip install -e ".[dev,ui]"
    playwright install chromium
    pytest tests/test_ui_browser.py
"""

import socket
import threading
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

import uvicorn  # noqa: E402

from meshright.server import app  # noqa: E402

from .conftest import save  # noqa: E402


@pytest.fixture(scope="module")
def base_url():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "the MeshRight server did not start"
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            chromium = p.chromium.launch(headless=True)
        except Exception as exc:  # no browser build on this machine
            pytest.skip(f"Chromium is not installed for Playwright: {exc}")
        try:
            yield chromium
        finally:
            chromium.close()


@pytest.fixture
def page(browser, base_url):
    """A fresh visit. Any JavaScript error on the page fails the test."""
    context = browser.new_context()
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.goto(base_url)
    try:
        yield page
    finally:
        context.close()
    assert errors == []


def skip_printer(page):
    """A first visit asks which printer you use. Answer 'Not now'."""
    page.wait_for_selector("#printer-dialog[open]")
    page.click("#printer-dialog button[value=cancel]")


def open_sample(page, name="Broken scan"):
    page.locator("#samples .sample-list button", has_text=name).click()
    page.wait_for_selector("#card:not([hidden])")
    page.wait_for_selector("#card-body button")


def score(page) -> int:
    return int(page.inner_text("#card-score"))


def test_first_visit_asks_for_a_printer_and_offers_samples(page):
    assert page.title() == "MeshRight"
    skip_printer(page)
    assert not page.evaluate("document.querySelector('#printer-dialog').open")
    assert page.is_visible("#drop-hint")
    page.wait_for_selector("#samples .sample-list button")
    assert page.locator("#samples .sample-list button").count() >= 3


def test_a_sample_opens_with_a_score_and_a_next_step(page):
    skip_printer(page)
    open_sample(page)
    assert 0 <= score(page) < 100
    assert page.inner_text("#card-verdict").strip()
    assert "triangles" in page.inner_text("#corner-tris")
    assert page.locator("#card-body button.primary").count() == 1
    assert page.is_hidden("#drop-hint")


def test_clean_up_raises_the_score_and_undo_puts_it_back(page):
    skip_printer(page)
    open_sample(page)
    before = score(page)
    assert page.is_disabled("#undo")
    page.locator("#card-body button", has_text="Make it printable").click()
    page.wait_for_selector("#cleanup-dialog[open]")
    page.click("#cleanup-apply")
    page.wait_for_function(
        "before => Number(document.querySelector('#card-score').textContent) > before", arg=before, timeout=60000
    )
    assert not page.evaluate("document.querySelector('#cleanup-dialog').open")
    assert page.is_enabled("#undo")
    page.click("#undo")
    page.wait_for_function(
        "before => Number(document.querySelector('#card-score').textContent) === before", arg=before, timeout=30000
    )


def test_a_file_chosen_from_the_computer_is_checked(page, cube_with_hole, tmp_path):
    skip_printer(page)
    page.set_input_files("#file-input", str(save(cube_with_hole, tmp_path, "holed-cube.stl")))
    page.wait_for_selector("#card:not([hidden])")
    page.wait_for_selector("#card-body button")
    assert score(page) < 100
    assert "20 × 20 × 20 mm" in page.inner_text("#corner-size")


def test_help_opens(page):
    skip_printer(page)
    page.click("#help-open")
    page.wait_for_selector("#help-dialog[open]")


def test_a_saved_printer_is_remembered(page):
    page.wait_for_selector("#printer-dialog[open]")
    page.click("#printer-dialog button[value=save]")
    page.wait_for_function("!document.querySelector('#printer-dialog').open")
    page.reload()
    page.wait_for_selector("#samples .sample-list button")
    assert not page.evaluate("document.querySelector('#printer-dialog').open")
    assert page.inner_text("#printer-name").strip()


# ---------------------------------------------------------------- taking a model into CAD


def open_plate(page, tmp_path, turn=0.0):
    """A drilled plate, opened in Advanced mode where the CAD tools live."""
    from .test_cad import plate, tilted

    skip_printer(page)
    part = tilted(plate(), turn) if turn else plate()
    page.set_input_files("#file-input", str(save(part, tmp_path, "plate.stl")))
    page.wait_for_selector("#card:not([hidden])")
    page.wait_for_selector("#card-body button")
    page.click("[data-mode=advanced]")
    page.wait_for_selector("[data-tool=prepare_for_cad]", state="visible")


def run_tool(page, name):
    page.click(f"[data-tool={name}]")
    page.wait_for_selector("#tool-dialog[open]")
    page.click("#tool-dialog button[value=apply]")
    page.wait_for_function(
        "() => { const s = document.querySelector('#status'); return !s.hidden && !s.textContent.includes('…'); }",
        timeout=120000,
    )
    return page.inner_text("#status")


def test_prepare_for_cad_squares_a_tilted_part_and_undo_works(page, tmp_path):
    open_plate(page, tmp_path, turn=12)
    assert "80 × 50 × 21 mm" not in page.inner_text("#corner-size")
    said = run_tool(page, "prepare_for_cad")
    assert "Turned it" in said and "12" in said
    page.wait_for_function("document.querySelector('#corner-size').textContent.includes('80 × 50 × 21 mm')")
    assert page.is_enabled("#undo")
    page.click("#undo")
    page.wait_for_function("!document.querySelector('#corner-size').textContent.includes('80 × 50 × 21 mm')")


def test_measure_for_cad_lists_the_holes_and_changes_nothing(page, tmp_path):
    open_plate(page, tmp_path)
    triangles = page.inner_text("#corner-tris")
    page.click("[data-tool=measure_for_cad]")
    page.wait_for_selector("#note-dialog[open]", timeout=120000)
    said = page.inner_text("#note-text")
    assert "80.00 mm left to right, 50.00 mm front to back, 21.00 mm tall" in said
    for size in ("5.00 mm", "8.00 mm", "12.00 mm"):
        assert size in said
    assert page.inner_text("#corner-tris") == triangles


def test_outline_drawing_previews_and_saves_both_files(page, tmp_path):
    open_plate(page, tmp_path)
    page.click("#outline-start")
    page.wait_for_selector("#outline-dialog[open]")
    page.wait_for_function("document.querySelector('#outline-text').textContent.includes('outline')")
    first = page.inner_text("#outline-text")
    assert "1 outline, 1 of them round" in first  # half way up only the round boss is cut
    assert page.evaluate("document.querySelector('#outline-preview').naturalWidth") > 0
    assert page.is_enabled("#outline-dxf") and page.is_enabled("#outline-svg")

    page.select_option("#outline-axis", "x")
    page.wait_for_function("was => document.querySelector('#outline-text').textContent !== was", arg=first)

    # low down the cut goes through the plate and its drilled holes
    page.select_option("#outline-axis", "z")
    page.evaluate("""() => { const s = document.querySelector('#outline-at'); s.value = 10;
                             s.dispatchEvent(new Event('input', { bubbles: true })); }""")
    page.wait_for_function("document.querySelector('#outline-text').textContent.includes('Cut 2.10 mm')")
    assert "of them round" in page.inner_text("#outline-text")
    for kind, start in (("dxf", "0\nSECTION"), ("svg", "<svg")):
        with page.expect_download() as got:
            page.click(f"#outline-{kind}")
        path = tmp_path / got.value.suggested_filename
        got.value.save_as(path)
        assert path.suffix == f".{kind}"
        text = path.read_text()
        assert start in text[:200]
        assert ("CIRCLE" in text) if kind == "dxf" else ("<circle" in text)
        page.wait_for_function("document.querySelector('#outline-text').textContent.includes('Saved as')")
    page.keyboard.press("Escape")
    page.wait_for_function("!document.querySelector('#outline-dialog').open")


def test_outline_drawing_needs_a_model_first(page):
    skip_printer(page)
    page.click("[data-mode=advanced]")
    assert page.is_hidden("#outline-start") or page.is_disabled("#outline-start")


def test_cad_check_gives_a_score_and_changes_nothing(page, tmp_path):
    open_plate(page, tmp_path)
    triangles = page.inner_text("#corner-tris")
    page.click("[data-tool=check_for_cad]")
    page.wait_for_selector("#note-dialog[open]", timeout=120000)
    said = page.inner_text("#note-text")
    assert "CAD score: 100 out of 100" in said and "Yes, this part can be rebuilt reliably" in said
    assert page.inner_text("#corner-tris") == triangles


def test_rebuild_as_a_clean_part_replaces_a_scan_and_undo_works(page, tmp_path):
    from .test_cad import scan_of_plate, tilted

    skip_printer(page)
    page.set_input_files("#file-input", str(save(tilted(scan_of_plate(0.05), 9), tmp_path, "scan.stl")))
    page.wait_for_selector("#card:not([hidden])")
    page.wait_for_selector("#card-body button")
    page.click("[data-mode=advanced]")
    run_tool(page, "prepare_for_cad")
    before = page.inner_text("#corner-tris")
    page.click("[data-tool=rebuild_for_cad]")
    page.wait_for_function(
        "before => document.querySelector('#corner-tris').textContent !== before", arg=before, timeout=120000)
    assert "CAD score" in page.inner_text("#status")
    page.click("#undo")
    page.wait_for_function("before => document.querySelector('#corner-tris').textContent === before", arg=before)


def open_advanced(page, mesh, tmp_path, name="part.stl"):
    skip_printer(page)
    page.set_input_files("#file-input", str(save(mesh, tmp_path, name)))
    page.wait_for_selector("#card:not([hidden])")
    page.wait_for_selector("#card-body button")
    page.click("[data-mode=advanced]")
    page.wait_for_selector("[data-tool=fill_curved]", state="visible")


def test_fill_holes_says_how_many_it_will_fill_before_you_run_it(page, tmp_path):
    from .test_scan_tools_nov import two_hole_ball

    open_advanced(page, two_hole_ball(), tmp_path)
    page.click("[data-tool=fill_curved]")
    page.wait_for_selector("#tool-live:not([hidden])")
    assert "all 2 holes" in page.inner_text("#tool-live")
    page.click("#tool-fields [role=radio]:has-text('20 mm')")
    page.wait_for_function("document.querySelector('#tool-live').textContent.includes('Fills 1 of 2 holes')")
    # Custom shows the exact number and it still drives the count.
    page.click("#tool-fields [role=radio]:has-text('Custom')")
    page.fill("#tool-fields [data-param=max_hole_mm]", "1")
    page.wait_for_function("document.querySelector('#tool-live').textContent.includes('Nothing would be filled')")
    page.click("#tool-fields [role=radio]:has-text('20 mm')")
    page.click("#tool-dialog button[value=apply]")
    page.wait_for_function("document.querySelector('#status').textContent.includes('wider than 20 mm')", timeout=60000)


def test_fill_holes_can_leave_the_round_ones_open(page, tmp_path):
    from .test_scan_tools_nov import ball_with_holes, round_hole, torn_hole

    open_advanced(page, ball_with_holes(round_hole, torn_hole), tmp_path)
    page.click("[data-tool=fill_curved]")
    page.wait_for_selector("#tool-live:not([hidden])")
    assert "all 2 holes" in page.inner_text("#tool-live")
    assert not page.is_checked("#tool-options [data-param=keep_round]")  # off unless asked for
    page.check("#tool-options [data-param=keep_round]")
    page.wait_for_function("document.querySelector('#tool-live').textContent.includes('1 of those left open is round')")
    assert "Fills 1 of 2 holes" in page.inner_text("#tool-live")
    assert "torn rim. Repair a wound" in page.inner_text("#tool-live")  # the hint comes before the patch
    page.click("#tool-dialog button[value=apply]")
    page.wait_for_function("document.querySelector('#status').textContent.includes('1 round')", timeout=60000)
    assert "Repair a wound" in page.inner_text("#status")


def test_remove_spikes_has_a_button_and_reports_what_moved(page, tmp_path):
    from .test_scan_tools_nov import spiky_ball

    open_advanced(page, spiky_ball()[0], tmp_path)
    page.click("[data-tool=remove_spikes]")
    page.wait_for_selector("#tool-dialog[open]")
    page.click("#tool-dialog button[value=apply]")
    page.wait_for_function("document.querySelector('#status').textContent.includes('12 spikes')", timeout=60000)
    page.click("#undo")


def test_even_out_triangles_shows_before_and_after_side_by_side(page, tmp_path):
    import trimesh

    open_advanced(page, trimesh.creation.icosphere(subdivisions=5, radius=30), tmp_path, "ball.stl")
    assert page.is_hidden("#compare")
    page.click("[data-tool=remesh]")
    page.wait_for_selector("#tool-dialog[open]")
    page.click("#tool-dialog button[value=apply]")
    page.wait_for_selector("#compare:not([hidden])", timeout=120000)
    assert "20,480 triangles" in page.inner_text("#compare-before-count")
    assert "triangles" in page.inner_text("#compare-change")
    assert page.get_attribute("#compare-after", "src").startswith("data:image/png")
    # The panel must not cover Undo, and it goes away with the change it described.
    page.click("#undo")
    page.wait_for_selector("#compare", state="hidden")


def test_purpose_cards_open_their_tools(page, tmp_path):
    import trimesh

    open_advanced(page, trimesh.creation.icosphere(subdivisions=3, radius=30), tmp_path, "ball.stl")
    assert page.locator(".purpose .card").count() == 3
    page.click(".purpose [data-tool=scan_to_print]")
    page.wait_for_selector("#tool-dialog[open]")
    assert page.inner_text("#tool-title") == "Scan to print"
    assert page.locator("#tool-fields [role=radio][aria-checked=true]").inner_text() == "Standard"


def test_side_menu_folds_sections_and_the_whole_panel(page, tmp_path):
    import trimesh

    open_advanced(page, trimesh.creation.box(extents=(40, 20, 10)), tmp_path, "box.stl")
    # The dock sits on the left of the model.
    assert page.locator("#panel").bounding_box()["x"] < page.locator("#viewer").bounding_box()["x"]
    # A section folds shut and opens again.
    page.click("#sec-size .sec-toggle")
    assert page.is_hidden("#size-x")
    assert page.get_attribute("#sec-size .sec-toggle", "aria-expanded") == "false"
    page.click("#sec-size .sec-toggle")
    assert page.is_visible("#size-x")
    # The whole panel folds to a strip and comes back.
    page.click("#panel-close")
    assert page.is_hidden("#panel")
    page.click("#panel-strip")
    assert page.is_visible("#panel")
    # The slider resizes; the bar at the foot undoes it.
    assert page.input_value("#size-x") == "40"
    page.locator(".size-slide[data-axis=x]").fill("1")
    page.wait_for_function("document.querySelector('#size-x').value === '80'", timeout=30000)
    page.wait_for_function("!document.querySelector('#foot-undo').disabled")
    page.click("#foot-undo")
    page.wait_for_function("document.querySelector('#size-x').value === '40'", timeout=30000)

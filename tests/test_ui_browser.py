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

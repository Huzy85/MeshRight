"""Progress reports and Cancel for long steps."""

import threading
import time

import trimesh
from fastapi.testclient import TestClient

from meshright import progress
from meshright.document import Document
from meshright.server import _documents, _jobs, app


def test_report_outside_a_job_does_nothing():
    progress.report(0.5, "nothing running")  # no error, no job


def test_cancelled_step_leaves_the_model_unchanged():
    doc = Document(name="box.stl", original=trimesh.creation.box((10, 10, 10)))
    job = progress.Job("cleanup", "Cleanup")
    job.cancel.set()
    with progress.running(job):
        try:
            doc.apply("cleanup", {})
        except progress.Cancelled:
            pass
        else:
            raise AssertionError("a cancelled step must not finish")
    assert doc.history()["steps"] == []  # nothing added
    assert len(doc.mesh.faces) == 12


def test_progress_and_cancel_routes(monkeypatch):
    client = TestClient(app, base_url="http://127.0.0.1")
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=20)
    data = mesh.export(file_type="stl")
    doc_id = client.post("/api/open", files={"file": ("ball.stl", data)}).json()["doc_id"]
    assert client.get(f"/api/doc/{doc_id}/progress").json() == {"busy": False}
    assert client.post(f"/api/doc/{doc_id}/cancel").json()["cancelled"] is False

    # Slow cleanup down at its first report so there is time to cancel it.
    from meshright import repair

    real_plan = repair.plan_cleanup
    started = threading.Event()

    def slow_plan(*a, **k):
        started.set()
        for _ in range(100):
            time.sleep(0.05)
            progress.check()
        return real_plan(*a, **k)

    monkeypatch.setattr(repair, "plan_cleanup", slow_plan)
    before = len(_documents[doc_id].mesh.faces)
    result = {}

    def run():
        result["res"] = client.post(f"/api/doc/{doc_id}/action", json={"action": "cleanup", "params": {}})

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(10)
    state = client.get(f"/api/doc/{doc_id}/progress").json()
    assert state["busy"] and state["title"] and state["seconds"] >= 0
    assert client.post(f"/api/doc/{doc_id}/cancel").json()["cancelled"] is True
    worker.join(20)
    assert result["res"].status_code == 409
    assert "unchanged" in result["res"].json()["detail"]
    assert len(_documents[doc_id].mesh.faces) == before
    assert doc_id not in _jobs
    assert client.get(f"/api/doc/{doc_id}/progress").json() == {"busy": False}

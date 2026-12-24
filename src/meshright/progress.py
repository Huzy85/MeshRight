"""Progress and cancel for long steps.

A step runs in one worker thread. While it runs, the server keeps a Job for
its model: what is running, since when, how far along it is (when the step
can tell) and whether the user pressed Cancel.

Steps report with ``progress.report(fraction, note)`` at natural points.
Each report is also a place where a cancelled step stops, by raising
Cancelled. Library calls in between (hole filling, solid building) cannot be
interrupted, so a cancel takes effect at the next report. Whatever happens,
a cancelled step's result is thrown away and the model is left as it was.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


class Cancelled(BaseException):
    """The user cancelled the running step. Not an Exception, so that code
    with a second way to do something does not take it for a failure."""


@dataclass
class Job:
    action: str
    title: str
    started: float = field(default_factory=time.monotonic)
    fraction: float | None = None
    note: str = ""
    cancel: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> dict:
        return {
            "busy": True,
            "action": self.action,
            "title": self.title,
            "seconds": round(time.monotonic() - self.started, 1),
            "fraction": None if self.fraction is None else round(self.fraction, 3),
            "note": self.note,
            "cancelling": self.cancel.is_set(),
        }


_local = threading.local()


def current() -> Job | None:
    return getattr(_local, "job", None)


class running:
    """Context manager that makes ``job`` the current job of this thread."""

    def __init__(self, job: Job | None):
        self.job = job

    def __enter__(self) -> Job | None:
        self.previous = current()
        _local.job = self.job
        return self.job

    def __exit__(self, *exc) -> None:
        _local.job = self.previous


def report(fraction: float | None = None, note: str | None = None) -> None:
    """Say how far the running step is. Stops a cancelled step."""
    job = current()
    if job is None:
        return
    if fraction is not None:
        job.fraction = max(0.0, min(1.0, float(fraction)))
    if note is not None:
        job.note = note
    if job.cancel.is_set():
        raise Cancelled()


def check() -> None:
    """Stop here if the running step was cancelled."""
    report()


def cancelled() -> bool:
    job = current()
    return job is not None and job.cancel.is_set()

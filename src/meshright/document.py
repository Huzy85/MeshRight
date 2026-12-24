"""An open model and its history, so every step can be undone."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field

import numpy as np
import trimesh

from .actions import REGISTRY, run_action

log = logging.getLogger(__name__)

# Marks a self-crossing result that has not been worked out yet.
_UNKNOWN = object()

# Older steps are dropped beyond this to keep memory in check on big scans.
# The original is always kept, whatever happens. Undoing past the oldest kept
# step lands on the result of the last dropped step (the "base"), not on the
# original, so undo never jumps over steps the user did not undo.
MAX_UNDO_STEPS = 20

# Every step keeps a full copy of the mesh, so twenty steps on a 100 MB scan
# would hold 2 GB. Older steps are also dropped once the kept ones weigh more
# than this, however few there are. The newest step is always kept.
MAX_UNDO_BYTES = int(os.environ.get("MESHRIGHT_MAX_UNDO_MB", "1500")) * 1024 * 1024


def _buffers(mesh: trimesh.Trimesh) -> list[tuple[int, int]]:
    """(memory address, size) of each array a mesh holds: its points,
    triangles and colours. Steps that share an array (a move keeps the
    triangles, a colour step keeps both) are counted once by address."""
    out = []

    def add(arr) -> None:
        arr = np.asarray(arr)
        if arr.size:
            out.append((arr.__array_interface__["data"][0], int(arr.nbytes)))

    try:
        add(mesh.vertices)
        add(mesh.faces)
    except Exception:
        return []
    try:
        # Asking a plain mesh for its colours would make some up, so look
        # only when the mesh says it has them.
        visual = mesh.visual
        kind = getattr(visual, "kind", None)
        if kind == "vertex":
            add(visual.vertex_colors)
        elif kind == "face":
            add(visual.face_colors)
        elif kind == "texture":
            if visual.uv is not None:
                add(visual.uv)
            image = getattr(visual.material, "image", None) or getattr(visual.material, "baseColorTexture", None)
            if image is not None:
                out.append((id(image), image.width * image.height * len(image.getbands())))
    except Exception:  # noqa: BLE001 - an odd colour layout must not break undo
        pass
    return out


def mesh_bytes(mesh: trimesh.Trimesh) -> int:
    """Memory held by a mesh's points, triangles and colours."""
    return sum(size for _, size in _buffers(mesh))


def _share_unchanged(before: trimesh.Trimesh, after: trimesh.Trimesh) -> None:
    """Point the new mesh at the old mesh's triangle and point arrays where
    they did not change, so undo does not hold two copies. Meshes are never
    changed in place, so sharing is safe."""
    for name in ("faces", "vertices"):
        old, new = getattr(before, name), getattr(after, name)
        if old.shape == new.shape and old.dtype == new.dtype and np.array_equal(old, new):
            after._data.data[name] = old  # the tracked array itself, not a copy


@dataclass
class Step:
    action: str
    params: dict
    receipt: str
    mesh: trimesh.Trimesh
    crossing: object = _UNKNOWN


@dataclass
class Document:
    name: str
    original: trimesh.Trimesh
    steps: list[Step] = field(default_factory=list)
    position: int = 0  # how many of the steps are currently applied
    dropped: int = 0  # old steps forgotten to save memory
    original_crossing: object = _UNKNOWN
    # The mesh before the oldest kept step: the original until steps are dropped.
    base: trimesh.Trimesh | None = None
    base_crossing: object = _UNKNOWN
    # Guards this document's steps: one change at a time, and readers take a
    # consistent snapshot (other documents are not held up).
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)
    _checking: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def snapshot(self) -> trimesh.Trimesh:
        """The current mesh, read safely. Meshes are never changed in place,
        so the result stays valid while later steps are added."""
        with self.lock:
            return self.mesh

    @property
    def mesh(self) -> trimesh.Trimesh:
        if self.position:
            return self.steps[self.position - 1].mesh
        return self.original if self.base is None else self.base

    @property
    def can_undo(self) -> bool:
        return self.position > 0

    @property
    def can_redo(self) -> bool:
        return self.position < len(self.steps)

    def apply(self, action: str, params: dict | None = None) -> Step:
        from . import progress

        before = self.mesh
        mesh, receipt = run_action(before, action, params)
        progress.check()  # cancelled while the last part ran: keep the model as it was
        try:
            _share_unchanged(before, mesh)
        except Exception:  # noqa: BLE001 - sharing only saves memory
            log.debug("could not share arrays between steps", exc_info=True)
        step = Step(action, dict(params or {}), receipt, mesh)
        del self.steps[self.position:]  # a new step replaces anything undone
        self.steps.append(step)
        self._forget_oldest()
        self.position = len(self.steps)
        return step

    def _forget_oldest(self) -> None:
        """Drop the oldest steps while there are too many, or they hold too
        much memory. Meshes shared between steps (and the original) are
        counted once."""
        while len(self.steps) > 1 and (len(self.steps) > MAX_UNDO_STEPS or self.undo_bytes() > MAX_UNDO_BYTES):
            home, name, _ = self._crossing_home(1)
            known = getattr(home, name)
            oldest = self.steps.pop(0)
            self.base, self.base_crossing = oldest.mesh, known
            self.dropped += 1

    def undo_bytes(self) -> int:
        """Memory held by the kept steps, beyond the original."""
        seen = {address for address, _ in _buffers(self.original)}
        total = 0
        for step in self.steps:
            for address, size in _buffers(step.mesh):
                if address not in seen:
                    seen.add(address)
                    total += size
        return total

    def undo(self) -> None:
        if self.can_undo:
            self.position -= 1

    def redo(self) -> None:
        if self.can_redo:
            self.position += 1

    def revert(self) -> None:
        """Back to the file as it was opened. Can itself be undone."""
        if self.mesh is not self.original:
            del self.steps[self.position:]
            self.steps.append(Step("revert", {}, "Back to the original file", self.original))
            self._forget_oldest()
            self.position = len(self.steps)

    def _crossing_home(self, position: int) -> tuple[object, str, trimesh.Trimesh]:
        """Where the self-crossing result for a step is kept, and the mesh it
        belongs to. Moves, turns and scaling reuse the result from before them."""
        while position:
            step = self.steps[position - 1]
            act = REGISTRY.get(step.action)
            if step.action == "revert":
                return self, "original_crossing", self.original
            if step.crossing is not _UNKNOWN or act is None or not act.keeps_shape:
                return step, "crossing", step.mesh
            position -= 1
        if self.base is not None:
            return self, "base_crossing", self.base
        return self, "original_crossing", self.original

    def crossing(self):
        """Self-crossing faces of the current mesh, reusing earlier results
        when only moves, turns or scaling happened since."""
        from .analysis import find_crossing_faces

        home, name, mesh = self._crossing_home(self.position)
        if getattr(home, name) is _UNKNOWN:
            setattr(home, name, find_crossing_faces(mesh))
        return getattr(home, name)

    def crossing_so_far(self):
        """As crossing(), but on a big scan that is not checked yet it answers
        LATER at once, so the model can be shown while the check runs."""
        from .analysis import LATER, QUICK_CROSSING_TRIANGLES

        home, name, mesh = self._crossing_home(self.position)
        if getattr(home, name) is _UNKNOWN and len(mesh.faces) > QUICK_CROSSING_TRIANGLES:
            return LATER
        return self.crossing()

    def finish_crossing(self) -> None:
        """Work out the check that crossing_so_far() put off, without holding
        up changes to the model meanwhile."""
        from .analysis import find_crossing_faces

        with self.lock:
            home, name, mesh = self._crossing_home(self.position)
            if getattr(home, name) is not _UNKNOWN:
                return
        with self._checking:  # a second request waits for the first one's answer
            if getattr(home, name) is not _UNKNOWN:
                return
            found = find_crossing_faces(mesh)
            with self.lock:
                # Meanwhile old steps may have been dropped, and "the oldest
                # model" become another one. Keep the answer only for its own.
                for step in self.steps:
                    if step.mesh is mesh:
                        step.crossing = found
                if self.base is mesh:
                    self.base_crossing = found
                if self.original is mesh:
                    self.original_crossing = found

    def history(self) -> dict:
        return {
            "steps": [{"action": s.action, "params": s.params, "receipt": s.receipt} for s in self.steps],
            "position": self.position,
            "can_undo": self.can_undo,
            "can_redo": self.can_redo,
            "dropped": self.dropped,
        }

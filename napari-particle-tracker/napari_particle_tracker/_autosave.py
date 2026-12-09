"""Crash-safe autosave of the track validation state.

Every change to the kept, deleted or pending tracks (keep, delete, edit, add a manual track, run tracking)
schedules a short debounced write of all tracks, with a ``status`` column, to a rolling CSV, so a closed or
crashed napari window does not lose work. Nothing here replaces the Export tab: autosave files are for recovery.

Where: ``~/napari_particle_tracker_autosave/`` (override with the ``NAPARI_PARTICLE_TRACKER_AUTOSAVE_DIR``
environment variable). One rolling file per image, ``<image>__autosave.csv``. The first write of a session moves any
file from an earlier session to ``<image>__autosave.<time of its last write>.csv``, so a new session never
overwrites an old recovery file. Writes are atomic (temp file, then rename), and an empty state never overwrites
anything.

To recover: open the CSV, keep the rows whose ``status`` is ``kept`` (add ``pending`` if you had not reviewed
them yet), and drop the ``status`` column if you need the plain ``frame, y, x, particle`` format.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

ENV_DIR = "NAPARI_PARTICLE_TRACKER_AUTOSAVE_DIR"
DEBOUNCE_MS = 800

_timers: dict = {}
_session_files: set = set()
_announced = False
_warned = False


def autosave_dir() -> Path:
    d = os.environ.get(ENV_DIR)
    return Path(d).expanduser() if d else Path.home() / "napari_particle_tracker_autosave"


def _image_info(viewer) -> tuple[str, str]:
    """(image path, image root) from the particle-tracking metadata on the viewer's layers."""
    for layer in getattr(viewer, "layers", []):
        meta = getattr(layer, "metadata", None) or {}
        pt = meta.get("particle_tracking") or {}
        path, root = pt.get("image_path"), pt.get("image_root")
        if path or root:
            path = str(path) if path else ""
            return path, str(root) if root else Path(path).stem
    return "", "unnamed_session"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "unnamed_session"


def write_autosave(viewer, state) -> Path | None:
    """Write all tracks of ``state`` (with ``status``) to the rolling autosave file; return its path."""
    df = state.all_tracks_df()
    if df is None or df.empty:
        return None  # never replace a good recovery file with nothing
    image_path, image_root = _image_info(viewer)
    out = df.copy()
    out["image_image_name"] = image_path
    first = [c for c in ("frame", "y", "x", "particle", "status", "image_image_name") if c in out.columns]
    out = out[first + [c for c in out.columns if c not in first]]

    folder = autosave_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{_safe(image_root)}__autosave.csv"
    if target not in _session_files:
        if target.exists():
            stamp = datetime.fromtimestamp(target.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
            os.replace(target, folder / f"{_safe(image_root)}__autosave.{stamp}.csv")
        _session_files.add(target)
    tmp = target.with_name(target.name + ".tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, target)
    return target


def _notify(kind: str, message: str) -> None:
    try:
        from napari.utils.notifications import show_info, show_warning

        (show_info if kind == "info" else show_warning)(message)
    except Exception:
        print(message)


def _run(viewer) -> None:
    global _announced, _warned
    try:
        from ._validation_state import get_validation_state

        state = get_validation_state(viewer)
        if state is None:
            return
        path = write_autosave(viewer, state)
        if path is not None and not _announced:
            _announced = True
            _notify("info", f"Autosave is on: {path}")
    except Exception as e:  # autosave must never interrupt annotation
        if not _warned:
            _warned = True
            _notify("warning", f"Autosave failed ({e}). Export your tracks manually.")


def schedule(viewer) -> None:
    """Write the autosave shortly after the latest change (debounced; immediate without a Qt event loop)."""
    try:
        from qtpy.QtCore import QTimer

        key = id(viewer)
        timer = _timers.get(key)
        if timer is None:
            timer = QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(lambda v=viewer: _run(v))
            _timers[key] = timer
        timer.start(DEBOUNCE_MS)
    except Exception:
        _run(viewer)

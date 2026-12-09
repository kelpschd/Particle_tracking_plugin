"""Autosave of the validation state (no napari or Qt needed: without a Qt event loop it writes immediately)."""
import pandas as pd
import pytest

from napari_particle_tracker import _autosave
from napari_particle_tracker._validation_state import (
    ValidationState,
    _STATE_REGISTRY,
    get_or_create_validation_state,
)


class _Layer:
    def __init__(self, metadata):
        self.metadata = metadata


class _Viewer:
    def __init__(self, image_path="/data/raw/sg100_Well1_1001.nd2"):
        self.layers = [_Layer({"particle_tracking": {"image_path": image_path, "image_root": "sg100_Well1_1001"}})]


def _tracks(pid, n=4):
    return pd.DataFrame({"particle": pid, "frame": range(n), "y": [float(i) for i in range(n)], "x": [2.0 * i for i in range(n)]})


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv(_autosave.ENV_DIR, str(tmp_path / "auto"))
    _autosave._session_files.clear()
    _autosave._timers.clear()
    _STATE_REGISTRY.clear()
    yield
    _STATE_REGISTRY.clear()


def _file(tmp_path):
    return tmp_path / "auto" / "sg100_Well1_1001__autosave.csv"


def test_changes_are_written_with_status_and_image_name(tmp_path):
    viewer = _Viewer()
    state = get_or_create_validation_state(viewer)
    state.pending_df = pd.concat([_tracks(0), _tracks(1)], ignore_index=True)
    state.keep(0)
    df = pd.read_csv(_file(tmp_path))
    assert set(df["status"]) == {"kept", "pending"}
    assert df[df.status == "kept"]["particle"].nunique() == 1
    assert (df["image_image_name"] == "/data/raw/sg100_Well1_1001.nd2").all()
    assert list(df.columns[:5]) == ["frame", "y", "x", "particle", "status"]


def test_delete_is_recorded(tmp_path):
    viewer = _Viewer()
    state = get_or_create_validation_state(viewer)
    state.pending_df = pd.concat([_tracks(0), _tracks(1)], ignore_index=True)
    state.delete(1)
    df = pd.read_csv(_file(tmp_path))
    assert set(df[df.particle == 1]["status"]) == {"deleted"}


def test_empty_state_never_writes_or_overwrites(tmp_path):
    viewer = _Viewer()
    state = get_or_create_validation_state(viewer)
    state.pending_df = pd.DataFrame()
    assert not _file(tmp_path).exists()
    state.pending_df = _tracks(0)
    before = _file(tmp_path).read_text()
    state.pending_df = pd.DataFrame()
    state.kept_df = pd.DataFrame()
    assert _file(tmp_path).read_text() == before


def test_new_session_keeps_the_old_recovery_file(tmp_path):
    viewer = _Viewer()
    state = get_or_create_validation_state(viewer)
    state.pending_df = _tracks(0)
    old_text = _file(tmp_path).read_text()
    # a new session: fresh state, session bookkeeping cleared
    _STATE_REGISTRY.clear()
    _autosave._session_files.clear()
    state2 = get_or_create_validation_state(_Viewer())
    state2.pending_df = _tracks(7)
    files = sorted(p.name for p in (tmp_path / "auto").iterdir())
    backups = [f for f in files if f.startswith("sg100_Well1_1001__autosave.2")]
    assert len(backups) == 1
    assert (tmp_path / "auto" / backups[0]).read_text() == old_text
    assert pd.read_csv(_file(tmp_path))["particle"].unique().tolist() == [7]
    assert not any(f.endswith(".tmp") for f in files)


def test_state_without_a_viewer_still_works():
    state = ValidationState()
    state.pending_df = _tracks(0)
    state.keep(0)
    assert state.n_kept == 1

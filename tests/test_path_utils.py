from __future__ import annotations

import pytest

from streamlit_app.app import _safe_artifact_dir
from utils.path_utils import resolve_project_output_dir


def test_output_dir_resolves_inside_project(tmp_path):
    assert resolve_project_output_dir("runs/search", tmp_path) == (tmp_path / "runs/search").resolve()


@pytest.mark.parametrize("value", ["../outside", "", "   "])
def test_output_dir_rejects_empty_or_parent_escape(tmp_path, value):
    with pytest.raises(ValueError, match="inside the project|empty"):
        resolve_project_output_dir(value, tmp_path)


def test_output_dir_rejects_symlink_escape(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    link = tmp_path / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this Windows host")

    with pytest.raises(ValueError, match="inside the project"):
        resolve_project_output_dir("linked/results", tmp_path)


def test_streamlit_artifact_dir_rejects_escape():
    assert _safe_artifact_dir("../outside") is None

"""Path validation helpers for user-controlled project paths."""

from __future__ import annotations

from pathlib import Path


def resolve_project_output_dir(value: str, project_root: Path) -> Path:
    """Resolve an output directory and require it to stay under ``project_root``.

    Resolving before checking also prevents a symlink inside the project from
    redirecting generated logs or checkpoints outside the project tree.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Output directory cannot be empty.")

    root = project_root.resolve()
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Output directory must remain inside the project directory.") from exc
    return candidate

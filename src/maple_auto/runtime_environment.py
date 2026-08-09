"""Configure third-party runtime state to remain inside the project workspace."""

from __future__ import annotations

import os
from pathlib import Path


def configure_vision_runtime_directories() -> dict[str, Path]:
    """Set writable project-local Ultralytics and Matplotlib directories.

    Project-specific environment variables can override both defaults. The
    function is idempotent and does not replace explicitly supplied
    ``YOLO_CONFIG_DIR`` or ``MPLCONFIGDIR`` values. Directory creation failures
    propagate because the libraries would otherwise fail later with less
    actionable cache or settings errors.
    """

    project_root = Path(__file__).resolve().parents[2]
    ultralytics_directory = Path(
        os.environ.get(
            "YOLO_CONFIG_DIR",
            os.environ.get(
                "MAPLE_ULTRALYTICS_CONFIG_DIR",
                str(project_root / ".ultralytics"),
            ),
        )
    ).expanduser()
    matplotlib_directory = Path(
        os.environ.get(
            "MPLCONFIGDIR",
            os.environ.get(
                "MAPLE_MATPLOTLIB_CONFIG_DIR",
                str(project_root / ".matplotlib"),
            ),
        )
    ).expanduser()
    ultralytics_directory.mkdir(parents=True, exist_ok=True)
    matplotlib_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ultralytics_directory))
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_directory))
    return {
        "ultralytics": ultralytics_directory,
        "matplotlib": matplotlib_directory,
    }

"""Launch the optional PyQt6 desktop application with an actionable dependency error."""

from __future__ import annotations


def main() -> None:
    """Import and start the UI only after confirming its optional dependency exists."""

    try:
        from maple_auto.ui.qt_app import main as run_qt_application
    except ModuleNotFoundError as error:
        if error.name == "PyQt6" or (error.name and error.name.startswith("PyQt6.")):
            raise SystemExit(
                "PyQt6 is required for maple-ui. Install with: "
                "python -m pip install --no-cache-dir -i "
                "https://pypi.tuna.tsinghua.edu.cn/simple -e '.[ui]'"
            ) from error
        raise
    run_qt_application()


if __name__ == "__main__":
    main()

"""Headless smoke test for the phase 1 PyQt desktop application shell."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

from maple_auto.ui.qt_app import MapleAutoMainWindow


def test_main_window_exposes_offline_phase_one_controls() -> None:
    """The desktop shell must provide source, model, template, and run controls."""

    application = QApplication.instance() or QApplication([])
    window = MapleAutoMainWindow()

    assert "Maple" in window.windowTitle()
    assert window.source_kind_combo.count() == 3
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    assert window.template_list.count() == 0

    window.close()
    application.processEvents()

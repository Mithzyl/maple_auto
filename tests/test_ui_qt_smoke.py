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


def test_resource_displays_are_always_visible_and_actions_default_to_50_percent() -> None:
    """Resource values stay visible while future HP/MP actions remain UI-only."""

    application = QApplication.instance() or QApplication([])
    window = MapleAutoMainWindow()

    assert window.hp_resource_progress_bar.isEnabled()
    assert window.mp_resource_progress_bar.isEnabled()
    assert window.experience_resource_progress_bar.isEnabled()
    assert window.hp_resource_progress_bar.format() == "等待数据"
    assert window.mp_resource_progress_bar.format() == "等待数据"
    assert window.experience_resource_progress_bar.format() == "等待数据"
    assert window.hp_resource_state_label.text() == "等待资源识别接入"
    assert window.mp_resource_state_label.text() == "等待资源识别接入"
    assert window.experience_resource_state_label.text() == "等待资源识别接入"

    assert not window.hp_recovery_action_checkbox.isChecked()
    assert not window.mp_recovery_action_checkbox.isChecked()
    assert window.hp_recovery_threshold_percent_spin.value() == 50
    assert window.mp_recovery_threshold_percent_spin.value() == 50

    window.hp_recovery_action_checkbox.setChecked(True)
    window.hp_recovery_threshold_percent_spin.setValue(42)
    application.processEvents()

    assert window.hp_recovery_action_checkbox.isChecked()
    assert window.hp_recovery_threshold_percent_spin.value() == 42
    assert window.hp_resource_progress_bar.format() == "等待数据"
    assert window.analysis_thread is None
    assert window.analysis_worker is None

    window.close()
    application.processEvents()

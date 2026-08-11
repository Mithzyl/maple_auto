"""Adapt the Qt-independent offline analysis runner to a cancellable QThread worker."""

from __future__ import annotations

from threading import Event

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from maple_auto.ui.offline_analysis import (
    OfflineAnalysisConfiguration,
    OfflineAnalysisRunner,
    OfflineAnalysisSummary,
)


class OfflineAnalysisWorker(QObject):
    """Run one validated offline analysis session outside the Qt UI thread."""

    result_ready = pyqtSignal(object)
    status_changed = pyqtSignal(str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, configuration: OfflineAnalysisConfiguration) -> None:
        """Store the immutable session configuration and an unset cancellation event."""

        super().__init__()
        self.configuration = configuration
        self._cancellation_requested = Event()

    @pyqtSlot()
    def run(self) -> None:
        """Execute analysis and convert uncaught failures into one UI-safe signal."""

        try:
            summary = OfflineAnalysisRunner().run(
                self.configuration,
                on_result=self.result_ready.emit,
                cancel_requested=self._cancellation_requested.is_set,
                on_status=self.status_changed.emit,
            )
        except Exception as error:  # Qt worker boundary must return failures to the UI.
            self.failed.emit(f"{type(error).__name__}: {error}")
            return
        self.completed.emit(summary)

    def request_cancel(self) -> None:
        """Request bounded cancellation without waiting for the worker event loop."""

        self._cancellation_requested.set()

    def is_cancel_requested(self) -> bool:
        """Return whether the UI has requested cancellation for diagnostics and tests."""

        return self._cancellation_requested.is_set()


def summary_status_text(summary: OfflineAnalysisSummary) -> str:
    """Return a concise Chinese completion message for one worker summary."""

    if summary.cancelled:
        return f"已停止，完成 {summary.processed_frame_count} 帧"
    return f"已完成，共分析 {summary.processed_frame_count} 帧"

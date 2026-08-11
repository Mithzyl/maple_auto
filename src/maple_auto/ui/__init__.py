"""Cross-platform desktop UI services and optional PyQt application."""

from .offline_analysis import (
    EntityModelConfiguration,
    OfflineAnalysisConfiguration,
    OfflineAnalysisResult,
    OfflineAnalysisRunner,
    OfflineAnalysisSummary,
)
from .offline_media import (
    OfflineFrame,
    OfflineMediaConfiguration,
    OfflineMediaKind,
    OfflineMediaReader,
)

__all__ = [
    "EntityModelConfiguration",
    "OfflineAnalysisConfiguration",
    "OfflineAnalysisResult",
    "OfflineAnalysisRunner",
    "OfflineAnalysisSummary",
    "OfflineFrame",
    "OfflineMediaConfiguration",
    "OfflineMediaKind",
    "OfflineMediaReader",
]

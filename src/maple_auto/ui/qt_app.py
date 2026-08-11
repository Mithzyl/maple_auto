"""Provide the phase 1 PyQt6 shell for bounded offline entity analysis."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2

from PyQt6.QtCore import QThread, Qt
from PyQt6.QtGui import QCloseEvent, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from maple_auto.ui.offline_analysis import (
    EntityModelConfiguration,
    OfflineAnalysisConfiguration,
    OfflineAnalysisResult,
    OfflineAnalysisSummary,
)
from maple_auto.ui.offline_media import (
    MAXIMUM_OFFLINE_FRAMES,
    OfflineMediaConfiguration,
    OfflineMediaKind,
    OfflineMediaReader,
)
from maple_auto.ui.qt_worker import OfflineAnalysisWorker, summary_status_text


SOURCE_KIND_LABELS = {
    OfflineMediaKind.IMAGE: "单张图片",
    OfflineMediaKind.IMAGE_DIRECTORY: "图片目录",
    OfflineMediaKind.VIDEO: "视频文件",
}
STATUS_LABELS = {
    "loading_model": "正在加载模型",
    "analysing": "正在分析",
    "cancelled": "正在停止",
    "completed": "分析完成",
}


class MapleAutoMainWindow(QMainWindow):
    """Configure and present one cancellable offline entity analysis session."""

    def __init__(self) -> None:
        """Build phase 1 controls without loading model weights or media eagerly."""

        super().__init__()
        self.setWindowTitle("Maple Auto 视觉研究 - 阶段1离线分析")
        self.resize(1280, 820)
        self.analysis_thread: QThread | None = None
        self.analysis_worker: OfflineAnalysisWorker | None = None
        self._preview_image: QImage | None = None
        self._last_failure_message: str | None = None

        self._build_interface()
        self._apply_visual_style()
        self._set_running_state(False)

    def _build_interface(self) -> None:
        """Create source, model, preview, result, and run-control widgets."""

        central_widget = QWidget(self)
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        heading_layout = QHBoxLayout()
        brand_layout = QVBoxLayout()
        brand_layout.setSpacing(0)
        title_label = QLabel("Maple Auto")
        title_label.setObjectName("brandLabel")
        subtitle_label = QLabel("离线视觉工作台 · 阶段1")
        subtitle_label.setObjectName("subtitleLabel")
        brand_layout.addWidget(title_label)
        brand_layout.addWidget(subtitle_label)
        self.mode_label = QLabel("模式：离线分析 · 不发送游戏输入")
        self.mode_label.setObjectName("modeLabel")
        heading_layout.addLayout(brand_layout)
        heading_layout.addStretch(1)
        heading_layout.addWidget(self.mode_label)
        root_layout.addLayout(heading_layout)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.configuration_panel = self._build_configuration_panel()
        main_splitter.addWidget(self.configuration_panel)
        main_splitter.addWidget(self._build_result_panel())
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
        main_splitter.setSizes([360, 880])
        root_layout.addWidget(main_splitter, 1)

        status_layout = QHBoxLayout()
        self.run_status_label = QLabel("未开始")
        self.run_status_label.setObjectName("runStatusLabel")
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.start_button = QPushButton("开始分析")
        self.start_button.setObjectName("primaryButton")
        self.start_button.setMinimumWidth(112)
        self.start_button.clicked.connect(self.start_analysis)
        self.stop_button = QPushButton("停止")
        self.stop_button.setObjectName("stopButton")
        self.stop_button.setMinimumWidth(80)
        self.stop_button.clicked.connect(self.stop_analysis)
        status_layout.addWidget(self.run_status_label)
        status_layout.addWidget(self.progress_bar, 1)
        status_layout.addWidget(self.start_button)
        status_layout.addWidget(self.stop_button)
        root_layout.addLayout(status_layout)

        self.setCentralWidget(central_widget)
        self.statusBar().showMessage("请选择离线来源和模型权重")

    def _build_configuration_panel(self) -> QWidget:
        """Create a scrollable panel for media, model, and optional templates."""

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.addWidget(self._build_source_group())
        layout.addWidget(self._build_model_group())
        layout.addWidget(self._build_recovery_action_group())
        layout.addWidget(self._build_template_group())
        layout.addStretch(1)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setWidget(container)
        scroll_area.setMinimumWidth(340)
        return scroll_area

    def _build_source_group(self) -> QGroupBox:
        """Create offline source type, path, and bounded frame controls."""

        group = QGroupBox("离线来源")
        form = QFormLayout(group)
        self.source_kind_combo = QComboBox()
        for source_kind, label in SOURCE_KIND_LABELS.items():
            self.source_kind_combo.addItem(label, source_kind)
        self.source_kind_combo.currentIndexChanged.connect(
            self._update_source_path_placeholder
        )
        form.addRow("来源类型", self.source_kind_combo)

        path_layout = QHBoxLayout()
        self.source_path_edit = QLineEdit()
        self.source_path_edit.setPlaceholderText("选择一张本地游戏截图")
        source_browse_button = QPushButton("浏览")
        source_browse_button.clicked.connect(self.browse_source)
        path_layout.addWidget(self.source_path_edit, 1)
        path_layout.addWidget(source_browse_button)
        form.addRow("来源路径", path_layout)

        self.maximum_frames_spin = QSpinBox()
        self.maximum_frames_spin.setRange(0, MAXIMUM_OFFLINE_FRAMES)
        self.maximum_frames_spin.setValue(0)
        self.maximum_frames_spin.setSpecialValueText("全部（最多10000）")
        form.addRow("最大帧数", self.maximum_frames_spin)
        return group

    def _build_model_group(self) -> QGroupBox:
        """Create model path, device, confidence, size, and duplicate controls."""

        group = QGroupBox("实体模型")
        form = QFormLayout(group)
        model_path_layout = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText("选择 YOLO26 .pt 权重")
        model_browse_button = QPushButton("浏览")
        model_browse_button.clicked.connect(self.browse_model)
        model_path_layout.addWidget(self.model_path_edit, 1)
        model_path_layout.addWidget(model_browse_button)
        form.addRow("模型权重", model_path_layout)

        self.device_combo = QComboBox()
        self.device_combo.addItem("自动", None)
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("Apple MPS", "mps")
        self.device_combo.addItem("CUDA 0", "0")
        form.addRow("推理设备", self.device_combo)

        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.01, 1.0)
        self.confidence_spin.setDecimals(2)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setValue(0.35)
        form.addRow("置信度", self.confidence_spin)

        self.image_size_spin = QSpinBox()
        self.image_size_spin.setRange(128, 2048)
        self.image_size_spin.setSingleStep(32)
        self.image_size_spin.setValue(640)
        form.addRow("输入尺寸", self.image_size_spin)

        self.duplicate_iou_spin = QDoubleSpinBox()
        self.duplicate_iou_spin.setRange(0.01, 1.0)
        self.duplicate_iou_spin.setDecimals(2)
        self.duplicate_iou_spin.setSingleStep(0.05)
        self.duplicate_iou_spin.setValue(0.70)
        form.addRow("同类去重 IoU", self.duplicate_iou_spin)
        return group

    def _build_template_group(self) -> QGroupBox:
        """Create optional own-player template list management controls."""

        group = QGroupBox("自己的角色模板（可选）")
        layout = QVBoxLayout(group)
        self.template_list = QListWidget()
        self.template_list.setMinimumHeight(110)
        layout.addWidget(self.template_list)
        button_layout = QHBoxLayout()
        add_button = QPushButton("添加模板")
        add_button.clicked.connect(self.add_templates)
        remove_button = QPushButton("移除选中")
        remove_button.clicked.connect(self.remove_selected_templates)
        button_layout.addWidget(add_button)
        button_layout.addWidget(remove_button)
        layout.addLayout(button_layout)
        hint = QLabel("不添加模板时只显示通用实体检测结果。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b;")
        layout.addWidget(hint)
        return group

    def _build_recovery_action_group(self) -> QGroupBox:
        """Create future Windows HP/MP action switches and threshold settings."""

        group = QGroupBox("恢复动作（Windows预留）")
        layout = QVBoxLayout(group)
        (
            hp_action_row,
            self.hp_recovery_action_checkbox,
            self.hp_recovery_threshold_percent_spin,
        ) = self._create_recovery_action_setting("HP")
        (
            mp_action_row,
            self.mp_recovery_action_checkbox,
            self.mp_recovery_threshold_percent_spin,
        ) = self._create_recovery_action_setting("MP")
        layout.addLayout(hp_action_row)
        layout.addLayout(mp_action_row)
        hint = QLabel(
            "仅保留当前界面选择；尚不调用恢复策略或按键。经验值只显示，不触发物品。"
        )
        hint.setObjectName("actionSettingHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return group

    def _create_recovery_action_setting(
        self,
        resource_name: str,
    ) -> tuple[QHBoxLayout, QCheckBox, QSpinBox]:
        """Build one disabled-by-default recovery action with a 50 percent threshold."""

        row = QHBoxLayout()
        checkbox = QCheckBox(f"启用 {resource_name} 恢复动作")
        threshold_label = QLabel("低于")
        threshold_spin = QSpinBox()
        threshold_spin.setRange(1, 100)
        threshold_spin.setValue(50)
        threshold_spin.setSuffix("%")
        threshold_spin.setMaximumWidth(78)
        threshold_spin.setToolTip(
            f"未来 Windows 恢复动作在 {resource_name} 低于此比例时触发"
        )
        row.addWidget(checkbox)
        row.addStretch(1)
        row.addWidget(threshold_label)
        row.addWidget(threshold_spin)
        return row, checkbox, threshold_spin

    def _build_result_panel(self) -> QWidget:
        """Create aspect-fitted preview, frame metadata, and detection table."""

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        self.preview_label = QLabel("离线预览将在这里显示")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(640, 360)
        self.preview_label.setStyleSheet(
            "background: #111827; color: #94a3b8; border-radius: 6px;"
        )
        layout.addWidget(self.preview_label, 1)

        metadata_layout = QHBoxLayout()
        self.frame_label = QLabel("帧：-")
        self.source_label = QLabel("来源：-")
        self.entity_count_label = QLabel("实体：0")
        self.own_player_label = QLabel("自己：未配置")
        metadata_layout.addWidget(self.frame_label)
        metadata_layout.addWidget(self.source_label, 1)
        metadata_layout.addWidget(self.entity_count_label)
        metadata_layout.addWidget(self.own_player_label)
        layout.addLayout(metadata_layout)

        layout.addWidget(self._build_resource_status_strip())

        self.detection_table = QTableWidget(0, 4)
        self.detection_table.setHorizontalHeaderLabels(
            ["类别", "置信度", "边界框", "脚点"]
        )
        self.detection_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.detection_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.detection_table.setAlternatingRowColors(True)
        self.detection_table.horizontalHeader().setStretchLastSection(True)
        self.detection_table.setMinimumHeight(160)
        layout.addWidget(self.detection_table)
        return panel

    def _build_resource_status_strip(self) -> QGroupBox:
        """Create compact HP, MP, and experience placeholders below the preview."""

        group = QGroupBox("HUD 资源状态 · 界面预留")
        group.setObjectName("resourceStatusGroup")
        group.setMaximumHeight(116)
        layout = QHBoxLayout(group)
        layout.setContentsMargins(4, 12, 4, 4)
        layout.setSpacing(0)

        (
            hp_metric,
            self.hp_resource_value_label,
            self.hp_resource_progress_bar,
            self.hp_resource_state_label,
        ) = self._create_resource_display("HP", "hpResourceProgress")
        (
            mp_metric,
            self.mp_resource_value_label,
            self.mp_resource_progress_bar,
            self.mp_resource_state_label,
        ) = self._create_resource_display("MP", "mpResourceProgress")
        (
            experience_metric,
            self.experience_resource_value_label,
            self.experience_resource_progress_bar,
            self.experience_resource_state_label,
        ) = self._create_resource_display(
            "经验值",
            "experienceResourceProgress",
        )
        for metric_index, metric in enumerate(
            (hp_metric, mp_metric, experience_metric)
        ):
            if metric_index > 0:
                divider = QFrame()
                divider.setFrameShape(QFrame.Shape.VLine)
                divider.setObjectName("resourceDivider")
                layout.addWidget(divider)
            layout.addWidget(metric, 1)
        return group

    def _create_resource_display(
        self,
        resource_name: str,
        progress_object_name: str,
    ) -> tuple[QWidget, QLabel, QProgressBar, QLabel]:
        """Build one always-visible resource placeholder awaiting observation data."""

        metric = QWidget()
        metric.setObjectName("resourceMetric")
        metric_layout = QVBoxLayout(metric)
        metric_layout.setContentsMargins(12, 2, 12, 2)
        metric_layout.setSpacing(2)

        heading_layout = QHBoxLayout()
        heading_layout.setSpacing(8)
        resource_name_label = QLabel(resource_name)
        resource_name_label.setObjectName("resourceNameLabel")
        resource_value_label = QLabel("--")
        resource_value_label.setObjectName("resourceValueLabel")
        heading_layout.addWidget(resource_name_label)
        heading_layout.addStretch(1)
        heading_layout.addWidget(resource_value_label)
        metric_layout.addLayout(heading_layout)

        progress_bar = QProgressBar()
        progress_bar.setObjectName(progress_object_name)
        progress_bar.setRange(0, 10_000)
        progress_bar.setValue(0)
        progress_bar.setFormat("等待数据")
        progress_bar.setTextVisible(True)
        metric_layout.addWidget(progress_bar)

        resource_state_label = QLabel("等待资源识别接入")
        resource_state_label.setObjectName("resourceStateLabel")
        metric_layout.addWidget(resource_state_label)
        return metric, resource_value_label, progress_bar, resource_state_label

    def _apply_visual_style(self) -> None:
        """Apply one restrained operational theme with preview-led hierarchy."""

        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #f5f7fa;
                color: #172033;
                font-size: 13px;
            }
            QLabel#brandLabel {
                font-size: 25px;
                font-weight: 700;
                color: #0f172a;
            }
            QLabel#subtitleLabel {
                color: #64748b;
                font-size: 12px;
            }
            QLabel#modeLabel {
                padding: 7px 11px;
                border-radius: 5px;
                background: #dbeafe;
                color: #1e3a8a;
                font-weight: 600;
            }
            QLabel#runStatusLabel {
                color: #334155;
                font-weight: 600;
                min-width: 130px;
            }
            QLabel#actionSettingHint, QLabel#resourceStateLabel {
                color: #64748b;
                font-size: 12px;
            }
            QLabel#resourceNameLabel {
                color: #475569;
                font-weight: 600;
            }
            QLabel#resourceValueLabel {
                color: #0f172a;
                font-size: 18px;
                font-weight: 700;
            }
            QGroupBox {
                border: 0;
                border-top: 1px solid #dbe1e8;
                margin-top: 14px;
                padding-top: 12px;
                font-weight: 600;
                color: #334155;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 0;
                padding-right: 8px;
                background: #f5f7fa;
            }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {
                min-height: 30px;
                border: 1px solid #cbd5e1;
                border-radius: 5px;
                background: #ffffff;
                padding: 0 7px;
                selection-background-color: #2563eb;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus,
            QDoubleSpinBox:focus, QListWidget:focus {
                border: 1px solid #2563eb;
            }
            QCheckBox {
                min-height: 28px;
                spacing: 8px;
                color: #334155;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
            }
            QPushButton {
                min-height: 30px;
                border: 1px solid #cbd5e1;
                border-radius: 5px;
                background: #ffffff;
                padding: 0 12px;
            }
            QPushButton:hover { background: #f8fafc; }
            QPushButton:disabled { color: #94a3b8; background: #eef2f6; }
            QPushButton#primaryButton {
                border: 1px solid #1d4ed8;
                background: #2563eb;
                color: #ffffff;
                font-weight: 600;
            }
            QPushButton#primaryButton:hover { background: #1d4ed8; }
            QPushButton#stopButton:enabled {
                color: #b42318;
                border-color: #f3b4ae;
                background: #fff7f6;
            }
            QProgressBar {
                min-height: 18px;
                border: 0;
                border-radius: 4px;
                background: #e2e8f0;
                text-align: center;
                color: #334155;
            }
            QProgressBar::chunk { background: #2563eb; border-radius: 4px; }
            QProgressBar:disabled {
                background: #edf1f5;
                color: #94a3b8;
            }
            QProgressBar#hpResourceProgress::chunk { background: #dc4c4c; }
            QProgressBar#mpResourceProgress::chunk { background: #3979d6; }
            QProgressBar#experienceResourceProgress::chunk { background: #65a30d; }
            QFrame#resourceDivider {
                color: #dbe1e8;
                margin: 2px 0;
            }
            QTableWidget {
                border: 1px solid #dbe1e8;
                border-radius: 5px;
                background: #ffffff;
                alternate-background-color: #f8fafc;
                gridline-color: #eef2f6;
            }
            QHeaderView::section {
                border: 0;
                border-bottom: 1px solid #dbe1e8;
                background: #f8fafc;
                color: #475569;
                padding: 7px;
                font-weight: 600;
            }
            QSplitter::handle { background: #e2e8f0; width: 1px; }
            QStatusBar { border-top: 1px solid #dbe1e8; color: #64748b; }
            """
        )

    def browse_source(self) -> None:
        """Choose a local file or directory matching the selected source kind."""

        source_kind = self.source_kind_combo.currentData()
        if source_kind is OfflineMediaKind.IMAGE_DIRECTORY:
            selected_path = QFileDialog.getExistingDirectory(self, "选择图片目录")
        elif source_kind is OfflineMediaKind.VIDEO:
            selected_path, _ = QFileDialog.getOpenFileName(
                self,
                "选择视频",
                filter="视频 (*.avi *.mkv *.mov *.mp4 *.webm);;所有文件 (*)",
            )
        else:
            selected_path, _ = QFileDialog.getOpenFileName(
                self,
                "选择游戏截图",
                filter="图片 (*.bmp *.jpeg *.jpg *.png *.webp);;所有文件 (*)",
            )
        if selected_path:
            self.source_path_edit.setText(selected_path)

    def browse_model(self) -> None:
        """Choose a local Ultralytics model weight file without loading it yet."""

        selected_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 YOLO26 权重",
            filter="PyTorch 权重 (*.pt);;所有文件 (*)",
        )
        if selected_path:
            self.model_path_edit.setText(selected_path)

    def add_templates(self) -> None:
        """Append unique own-player template paths selected by the user."""

        selected_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "添加自己的角色模板",
            filter="图片 (*.bmp *.jpeg *.jpg *.png *.webp);;所有文件 (*)",
        )
        existing_paths = {
            self.template_list.item(index).data(Qt.ItemDataRole.UserRole)
            for index in range(self.template_list.count())
        }
        for selected_path in selected_paths:
            normalized_path = str(Path(selected_path).expanduser().resolve())
            if normalized_path in existing_paths:
                continue
            item = QListWidgetItem(Path(normalized_path).name)
            item.setToolTip(normalized_path)
            item.setData(Qt.ItemDataRole.UserRole, normalized_path)
            self.template_list.addItem(item)
            existing_paths.add(normalized_path)

    def remove_selected_templates(self) -> None:
        """Remove selected template rows without deleting the underlying image files."""

        for item in self.template_list.selectedItems():
            row = self.template_list.row(item)
            self.template_list.takeItem(row)

    def build_analysis_configuration(self) -> OfflineAnalysisConfiguration:
        """Convert current widget values into validated cross-platform data objects."""

        source_text = self.source_path_edit.text().strip()
        model_text = self.model_path_edit.text().strip()
        if not source_text:
            raise ValueError("请选择离线图片、图片目录或视频")
        if not model_text:
            raise ValueError("请选择 YOLO26 模型权重")
        template_paths = tuple(
            Path(self.template_list.item(index).data(Qt.ItemDataRole.UserRole))
            for index in range(self.template_list.count())
        )
        configuration = OfflineAnalysisConfiguration(
            media=OfflineMediaConfiguration(
                kind=self.source_kind_combo.currentData(),
                source_path=Path(source_text).expanduser(),
                maximum_frames=self.maximum_frames_spin.value(),
            ),
            model=EntityModelConfiguration(
                model_path=Path(model_text).expanduser(),
                template_paths=template_paths,
                confidence_threshold=self.confidence_spin.value(),
                image_size=self.image_size_spin.value(),
                duplicate_iou_threshold=self.duplicate_iou_spin.value(),
                device=self.device_combo.currentData(),
            ),
        )
        configuration.validate()
        return configuration

    def start_analysis(self) -> None:
        """Validate settings and start exactly one background analysis worker."""

        if self.analysis_thread is not None:
            return
        try:
            configuration = self.build_analysis_configuration()
            estimated_frame_count = OfflineMediaReader(
                configuration.media
            ).estimate_frame_count()
        except Exception as error:
            QMessageBox.warning(self, "无法开始分析", str(error))
            return

        self._last_failure_message = None
        self._prepare_progress(estimated_frame_count)
        self._set_running_state(True)
        self.run_status_label.setText("正在启动")
        self.statusBar().showMessage("正在创建后台分析任务")

        thread = QThread(self)
        worker = OfflineAnalysisWorker(configuration)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.status_changed.connect(self._handle_worker_status)
        worker.result_ready.connect(self._handle_analysis_result)
        worker.completed.connect(self._handle_analysis_completed)
        worker.completed.connect(worker.deleteLater)
        worker.completed.connect(thread.quit)
        worker.failed.connect(self._handle_analysis_failed)
        worker.failed.connect(worker.deleteLater)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._handle_thread_finished)
        self.analysis_thread = thread
        self.analysis_worker = worker
        thread.start()

    def stop_analysis(self) -> None:
        """Request cooperative cancellation and keep displaying the latest valid frame."""

        if self.analysis_worker is None:
            return
        self.analysis_worker.request_cancel()
        self.stop_button.setEnabled(False)
        self.run_status_label.setText("正在停止")
        self.statusBar().showMessage("已请求停止，正在等待当前推理结束")

    def _handle_worker_status(self, status: str) -> None:
        """Translate stable worker state values into concise user-facing text."""

        status_text = STATUS_LABELS.get(status, status)
        self.run_status_label.setText(status_text)
        self.statusBar().showMessage(status_text)

    def _handle_analysis_result(self, result: OfflineAnalysisResult) -> None:
        """Present the newest frame and replace, rather than append, entity rows."""

        self._set_preview_frame(result.rendered_frame_bgr)
        self.frame_label.setText(f"帧：{result.frame_index}")
        self.source_label.setText(f"来源：{result.source_label}")
        self.entity_count_label.setText(f"实体：{len(result.detections)}")
        own_player_text = (
            result.own_player.status.value if result.own_player is not None else "未配置"
        )
        self.own_player_label.setText(f"自己：{own_player_text}")
        self._replace_detection_rows(result)
        if self.progress_bar.maximum() > 0:
            self.progress_bar.setValue(
                min(result.frame_index + 1, self.progress_bar.maximum())
            )

    def _replace_detection_rows(self, result: OfflineAnalysisResult) -> None:
        """Replace table content with detections from only the current displayed frame."""

        self.detection_table.setRowCount(len(result.detections))
        for row, detection in enumerate(result.detections):
            box = detection.bounding_box
            feet_x, feet_y = detection.feet
            values = (
                detection.class_name,
                f"{detection.confidence:.3f}",
                f"{box.left},{box.top} - {box.right},{box.bottom}",
                f"{feet_x:.1f},{feet_y:.1f}",
            )
            for column, value in enumerate(values):
                self.detection_table.setItem(row, column, QTableWidgetItem(value))
        self.detection_table.resizeColumnsToContents()

    def _handle_analysis_completed(self, summary: OfflineAnalysisSummary) -> None:
        """Display a successful or cancelled summary before the thread is cleaned up."""

        status_text = summary_status_text(summary)
        self.run_status_label.setText(status_text)
        self.statusBar().showMessage(status_text)
        if self.progress_bar.maximum() == 0:
            completed_frames = max(summary.processed_frame_count, 1)
            self.progress_bar.setRange(0, completed_frames)
            self.progress_bar.setValue(summary.processed_frame_count)
        elif not summary.cancelled:
            self.progress_bar.setValue(self.progress_bar.maximum())

    def _handle_analysis_failed(self, message: str) -> None:
        """Show one background failure and retain the last successfully rendered frame."""

        self._last_failure_message = message
        self.run_status_label.setText("分析失败")
        self.statusBar().showMessage(message)
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
        QMessageBox.critical(self, "离线分析失败", message)

    def _handle_thread_finished(self) -> None:
        """Release worker references and return controls to their idle state."""

        thread = self.analysis_thread
        self.analysis_worker = None
        self.analysis_thread = None
        self._set_running_state(False)
        if self._last_failure_message is None and self.run_status_label.text() == "正在停止":
            self.run_status_label.setText("已停止")
        if thread is not None:
            thread.deleteLater()

    def _set_preview_frame(self, frame_bgr) -> None:
        """Copy one BGR array into an owned QImage and refresh aspect-fitted preview."""

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        height, width, channels = frame_rgb.shape
        bytes_per_line = channels * width
        self._preview_image = QImage(
            frame_rgb.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888,
        ).copy()
        self._refresh_preview_pixmap()

    def _refresh_preview_pixmap(self) -> None:
        """Scale the owned preview image to available label space without distortion."""

        if self._preview_image is None:
            return
        pixmap = QPixmap.fromImage(self._preview_image).scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(pixmap)

    def _prepare_progress(self, estimated_frame_count: int | None) -> None:
        """Configure determinate progress when metadata is known, otherwise show busy mode."""

        if estimated_frame_count is None:
            self.progress_bar.setRange(0, 0)
            return
        self.progress_bar.setRange(0, max(estimated_frame_count, 1))
        self.progress_bar.setValue(0)

    def _set_running_state(self, is_running: bool) -> None:
        """Enable only actions that are valid for the current worker lifecycle."""

        self.start_button.setEnabled(not is_running)
        self.stop_button.setEnabled(is_running)
        self.configuration_panel.setEnabled(not is_running)

    def _update_source_path_placeholder(self) -> None:
        """Explain the path expected by the currently selected source kind."""

        source_kind = self.source_kind_combo.currentData()
        placeholder_by_kind = {
            OfflineMediaKind.IMAGE: "选择一张本地游戏截图",
            OfflineMediaKind.IMAGE_DIRECTORY: "选择包含连续截图的目录",
            OfflineMediaKind.VIDEO: "选择本地视频文件",
        }
        self.source_path_edit.setPlaceholderText(placeholder_by_kind[source_kind])

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override name.
        """Keep the current preview aspect-fitted after the main window resizes."""

        super().resizeEvent(event)
        self._refresh_preview_pixmap()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override name.
        """Request cancellation and refuse to destroy a still-running inference thread."""

        if self.analysis_worker is not None:
            self.analysis_worker.request_cancel()
        if self.analysis_thread is not None and not self.analysis_thread.wait(3_000):
            QMessageBox.warning(
                self,
                "仍在停止",
                "模型仍在完成当前推理，请稍后再次关闭窗口。",
            )
            event.ignore()
            return
        event.accept()


def main() -> None:
    """Launch the phase 1 desktop application and return its Qt exit code."""

    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName("Maple Auto 视觉研究")
    window = MapleAutoMainWindow()
    window.show()
    raise SystemExit(application.exec())


if __name__ == "__main__":
    main()

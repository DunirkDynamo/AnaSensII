"""Pipeline tab widget for the AnaSens2 Qt GUI.

This module provides the user-facing controls for configuring and
launching the native analysis pipeline.  It is intentionally separated
from the actual pipeline logic so the GUI can remain responsive while
analysis runs in a subprocess.

Workflow from the user's perspective:
1. Select an input path and source format.
2. Choose single or batch mode.
3. Optionally configure preprocessing via dialog or JSON preset.
4. Choose which visualizations to render.
5. Click **Run Full Pipeline** → :attr:`PipelineTab.runRequested` fires.
6. The parent window (:class:`~anasens.interfaces.gui_app.AnaSensWindow`)
   spawns the analysis subprocess and streams progress to the log box.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from PySide6.QtCore import QProcess, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


@dataclass(slots=True)
class PipelineRunRequest:
    """Immutable snapshot of the user-selected pipeline options.

    Created by :meth:`PipelineTab.request_summary` and emitted via
    :attr:`PipelineTab.runRequested`.  The GUI app shell converts this
    into a subprocess argument list.

    Attributes:
        input_folder: Path string to the selected input file or folder.
        input_source: One of ``"legacy_csv"``, ``"json"``,
            ``"pssession"``.
        analysis_mode: ``"single"`` or ``"batch"``.
        cut_start_points: Points to remove from each scan start.
        cut_end_points: Points to remove from each scan end.
        post_cut_start_points: Points to remove from each scan start after
            preprocessing and before peak finding.
        post_cut_end_points: Points to remove from each scan end after
            preprocessing and before peak finding.
        smooth_window_length: SG filter window (must be odd).
        smooth_polyorder: SG polynomial order.
        baseline_algo: ``"snip"``, ``"rolling_ball"``, or ``"moving_average"``.
        baseline_snip_expected_fwhm: SNIP peak FWHM estimate.
        baseline_rolling_ball_half_window: Rolling-ball half-window (0 means auto).
        baseline_moving_average_window_size: MA rolling window.
        baseline_moving_average_forward: MA direction flag.
        baseline_moving_average_max_iter: MA convergence cap.
        drift_2d: Render 2-D drift scatter.
        drift_1d: Render 1-D drift line plot.
        overlay_scans: Render scan overlay with peak markers.
        preprocessing_overview: Render side-by-side preprocessing diagnostic plot.
        peak_tagging_enabled: Enable characteristic peak tagging.
        peak_tag_windows: List of configured peak-tag windows.
    """

    input_folder: str
    input_source: str
    analysis_mode: str
    cut_start_points: int
    cut_end_points: int
    post_cut_start_points: int
    post_cut_end_points: int
    smooth_window_length: int
    smooth_polyorder: int
    baseline_algo: str
    baseline_snip_expected_fwhm: int
    baseline_rolling_ball_half_window: int
    baseline_moving_average_window_size: int
    baseline_moving_average_forward: bool
    baseline_moving_average_max_iter: int
    drift_2d: bool
    drift_1d: bool
    overlay_scans: bool
    preprocessing_overview: bool
    peak_tagging_enabled: bool
    peak_tag_windows: list[dict[str, float | str]]


@dataclass(slots=True)
class PeakTagRule:
    """One user-defined characteristic-peak window."""

    name: str
    min_location: float
    max_location: float


@dataclass(slots=True)
class PreprocessSettings:
    """Editable preprocessing parameter set bound to the pipeline tab.

    Mirrors :class:`~anasens.config.PreprocessConfig` but lives in the
    GUI layer so it can be mutated by the settings dialog and JSON loader
    without touching the config module.
    """

    cut_start_points: int = 0
    cut_end_points: int = 0
    post_cut_start_points: int = 0
    post_cut_end_points: int = 0
    smooth_window_length: int = 17
    smooth_polyorder: int = 3
    baseline_algo: str = "snip"
    baseline_snip_expected_fwhm: int = 35
    baseline_rolling_ball_half_window: int = 0
    baseline_moving_average_window_size: int = 10
    baseline_moving_average_forward: bool = True
    baseline_moving_average_max_iter: int = 1000


class PreprocessSettingsDialog(QDialog):
    """Modal dialog for editing preprocessing stage parameters.

    Displays a form with spinboxes and comboboxes for every preprocessing
    parameter.  Algorithm-specific controls are enabled/disabled based on
    the selected baseline method so users only see relevant fields.

    Args:
        settings: Current preprocessing settings used to populate the form.
        parent: Optional parent widget.
    """

    def __init__(self, settings: PreprocessSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pipeline Preprocessing Settings")
        self.resize(560, 380)

        layout = QVBoxLayout(self)
        description = QLabel(
            "Customize preprocessing parameters for each stage in the analysis pipeline."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        form = QFormLayout()

        self.cut_start_spin = QSpinBox(self)
        self.cut_start_spin.setRange(0, 500000)
        self.cut_start_spin.setValue(settings.cut_start_points)
        form.addRow("Cut data: points from beginning", self.cut_start_spin)

        self.cut_end_spin = QSpinBox(self)
        self.cut_end_spin.setRange(0, 500000)
        self.cut_end_spin.setValue(settings.cut_end_points)
        form.addRow("Cut data: points from end", self.cut_end_spin)

        self.post_cut_start_spin = QSpinBox(self)
        self.post_cut_start_spin.setRange(0, 500000)
        self.post_cut_start_spin.setValue(settings.post_cut_start_points)
        form.addRow("Cut post-preprocess: points from beginning", self.post_cut_start_spin)

        self.post_cut_end_spin = QSpinBox(self)
        self.post_cut_end_spin.setRange(0, 500000)
        self.post_cut_end_spin.setValue(settings.post_cut_end_points)
        form.addRow("Cut post-preprocess: points from end", self.post_cut_end_spin)

        self.smooth_window_spin = QSpinBox(self)
        self.smooth_window_spin.setRange(3, 20001)
        self.smooth_window_spin.setSingleStep(2)
        self.smooth_window_spin.setValue(settings.smooth_window_length)
        form.addRow("Savgol smoothing: window length", self.smooth_window_spin)

        self.smooth_polyorder_spin = QSpinBox(self)
        self.smooth_polyorder_spin.setRange(1, 100)
        self.smooth_polyorder_spin.setValue(settings.smooth_polyorder)
        form.addRow("Savgol smoothing: polyorder", self.smooth_polyorder_spin)

        self.baseline_algo_combo = QComboBox(self)
        self.baseline_algo_combo.addItem("pybaselines - snip", "snip")
        self.baseline_algo_combo.addItem("pybaselines - rolling_ball", "rolling_ball")
        self.baseline_algo_combo.addItem("Ekidna moving average", "moving_average")
        current_index = self.baseline_algo_combo.findData(settings.baseline_algo)
        if current_index >= 0:
            self.baseline_algo_combo.setCurrentIndex(current_index)
        form.addRow("Baseline subtraction: method", self.baseline_algo_combo)
        self.baseline_algo_combo.currentIndexChanged.connect(self._sync_baseline_control_state)

        self.baseline_snip_fwhm_spin = QSpinBox(self)
        self.baseline_snip_fwhm_spin.setRange(1, 100000)
        self.baseline_snip_fwhm_spin.setValue(settings.baseline_snip_expected_fwhm)
        form.addRow("SNIP: expected FWHM", self.baseline_snip_fwhm_spin)

        self.baseline_rolling_ball_half_window_spin = QSpinBox(self)
        self.baseline_rolling_ball_half_window_spin.setRange(0, 100000)
        self.baseline_rolling_ball_half_window_spin.setValue(settings.baseline_rolling_ball_half_window)
        self.baseline_rolling_ball_half_window_spin.setToolTip("0 = auto window selection")
        form.addRow("Rolling ball: half window (0 = auto)", self.baseline_rolling_ball_half_window_spin)

        self.baseline_ma_window_spin = QSpinBox(self)
        self.baseline_ma_window_spin.setRange(1, 20001)
        self.baseline_ma_window_spin.setValue(settings.baseline_moving_average_window_size)
        form.addRow("Moving average: window size", self.baseline_ma_window_spin)

        self.baseline_ma_forward_combo = QComboBox(self)
        self.baseline_ma_forward_combo.addItems(["True", "False"])
        self.baseline_ma_forward_combo.setCurrentText("True" if settings.baseline_moving_average_forward else "False")
        form.addRow("Moving average: forward", self.baseline_ma_forward_combo)

        self.baseline_ma_max_iter_spin = QSpinBox(self)
        self.baseline_ma_max_iter_spin.setRange(1, 1000000)
        self.baseline_ma_max_iter_spin.setValue(settings.baseline_moving_average_max_iter)
        form.addRow("Moving average: max_iter", self.baseline_ma_max_iter_spin)

        self._update_baseline_control_state(str(self.baseline_algo_combo.currentData()))

        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def settings(self) -> PreprocessSettings:
        """Read and validate the current dialog control values.

        Enforces consistency constraints (odd window, polyorder < window)
        so the returned settings are always safe to pass to the pipeline.

        Returns:
            PreprocessSettings: Validated snapshot of the dialog state.
        """
        window_length = self.smooth_window_spin.value()
        if window_length % 2 == 0:
            window_length += 1

        polyorder = self.smooth_polyorder_spin.value()
        if polyorder >= window_length:
            polyorder = window_length - 1

        return PreprocessSettings(
            cut_start_points=self.cut_start_spin.value(),
            cut_end_points=self.cut_end_spin.value(),
            post_cut_start_points=self.post_cut_start_spin.value(),
            post_cut_end_points=self.post_cut_end_spin.value(),
            smooth_window_length=window_length,
            smooth_polyorder=max(1, polyorder),
            baseline_algo=str(self.baseline_algo_combo.currentData()),
            baseline_snip_expected_fwhm=self.baseline_snip_fwhm_spin.value(),
            baseline_rolling_ball_half_window=self.baseline_rolling_ball_half_window_spin.value(),
            baseline_moving_average_window_size=self.baseline_ma_window_spin.value(),
            baseline_moving_average_forward=self.baseline_ma_forward_combo.currentText() == "True",
            baseline_moving_average_max_iter=self.baseline_ma_max_iter_spin.value(),
        )

    def _sync_baseline_control_state(self) -> None:
        self._update_baseline_control_state(str(self.baseline_algo_combo.currentData()))

    def _update_baseline_control_state(self, algo: str) -> None:
        is_snip = algo == "snip"
        is_rolling_ball = algo == "rolling_ball"
        is_moving_average = algo == "moving_average"
        self.baseline_snip_fwhm_spin.setEnabled(is_snip)
        self.baseline_rolling_ball_half_window_spin.setEnabled(is_rolling_ball)
        self.baseline_ma_window_spin.setEnabled(is_moving_average)
        self.baseline_ma_forward_combo.setEnabled(is_moving_average)
        self.baseline_ma_max_iter_spin.setEnabled(is_moving_average)


class PeakTaggingDialog(QDialog):
    """Modal dialog for defining named peak-tagging windows."""

    def __init__(self, rules: list[PeakTagRule], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Set Peak Tags")
        self.resize(760, 520)
        self._rows: list[dict[str, Any]] = []

        layout = QVBoxLayout(self)

        description = QLabel(
            "Define named windows in peak-potential space. If a detected peak falls in multiple "
            "windows, it is assigned to the window whose center is closest to the peak location."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        controls = QHBoxLayout()
        self.add_button = QPushButton("Add Peak")
        self.add_button.clicked.connect(self._add_empty_row)
        controls.addWidget(self.add_button)

        self.load_button = QPushButton("Load From JSON...")
        self.load_button.clicked.connect(self._load_from_json)
        controls.addWidget(self.load_button)

        self.select_all_button = QPushButton("Select All")
        self.select_all_button.clicked.connect(self._select_all)
        controls.addWidget(self.select_all_button)

        self.unselect_all_button = QPushButton("Unselect All")
        self.unselect_all_button.clicked.connect(self._unselect_all)
        controls.addWidget(self.unselect_all_button)

        self.delete_selected_button = QPushButton("Delete Selected")
        self.delete_selected_button.clicked.connect(self._delete_selected)
        controls.addWidget(self.delete_selected_button)
        controls.addStretch(1)
        layout.addLayout(controls)

        header_layout = QGridLayout()
        header_layout.addWidget(QLabel("Select"), 0, 0)
        header_layout.addWidget(QLabel("Peak Name"), 0, 1)
        header_layout.addWidget(QLabel("Min Peak Location"), 0, 2)
        header_layout.addWidget(QLabel("Max Peak Location"), 0, 3)
        layout.addLayout(header_layout)

        self.rows_layout = QVBoxLayout()
        layout.addLayout(self.rows_layout)

        for rule in rules:
            self._add_row(rule)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def rules(self) -> list[PeakTagRule]:
        """Return validated peak-tag rules from the dialog rows."""
        extracted: list[PeakTagRule] = []
        for row in self._rows:
            name = row["name"].text().strip()
            if not name:
                continue

            min_location = float(row["min_location"].value())
            max_location = float(row["max_location"].value())
            if max_location < min_location:
                raise ValueError(f"Peak window '{name}' has max < min.")

            extracted.append(
                PeakTagRule(
                    name=name,
                    min_location=min_location,
                    max_location=max_location,
                )
            )

        return extracted

    def accept(self) -> None:
        """Validate rows before closing with accepted state."""
        try:
            self.rules()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Peak Tag Settings", str(exc))
            return
        super().accept()

    def _add_empty_row(self) -> None:
        self._add_row(PeakTagRule(name="", min_location=0.0, max_location=0.0))

    def _add_row(self, rule: PeakTagRule) -> None:
        row_layout = QHBoxLayout()
        selected = QCheckBox(self)
        row_layout.addWidget(selected)

        name_edit = QLineEdit(self)
        name_edit.setPlaceholderText("Peak name")
        name_edit.setText(rule.name)
        row_layout.addWidget(name_edit, 2)

        min_spin = QDoubleSpinBox(self)
        min_spin.setDecimals(6)
        min_spin.setRange(-1000000.0, 1000000.0)
        min_spin.setValue(rule.min_location)
        row_layout.addWidget(min_spin, 1)

        max_spin = QDoubleSpinBox(self)
        max_spin.setDecimals(6)
        max_spin.setRange(-1000000.0, 1000000.0)
        max_spin.setValue(rule.max_location)
        row_layout.addWidget(max_spin, 1)

        self.rows_layout.addLayout(row_layout)
        self._rows.append(
            {
                "layout": row_layout,
                "selected": selected,
                "name": name_edit,
                "min_location": min_spin,
                "max_location": max_spin,
            }
        )

    def _select_all(self) -> None:
        for row in self._rows:
            row["selected"].setChecked(True)

    def _unselect_all(self) -> None:
        for row in self._rows:
            row["selected"].setChecked(False)

    def _delete_selected(self) -> None:
        kept_rows: list[dict[str, Any]] = []
        for row in self._rows:
            if row["selected"].isChecked():
                while row["layout"].count():
                    item = row["layout"].takeAt(0)
                    widget = item.widget()
                    if widget is not None:
                        widget.deleteLater()
                self.rows_layout.removeItem(row["layout"])
            else:
                kept_rows.append(row)

        self._rows = kept_rows

    def _load_from_json(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Peak Tag Settings JSON",
            "",
            "JSON files (*.json);;All files (*.*)",
        )
        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            rules = self._rules_from_json_payload(payload)
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Peak Tag JSON", str(exc))
            return

        self._replace_rows(rules)

    def _replace_rows(self, rules: list[PeakTagRule]) -> None:
        for row in self._rows:
            while row["layout"].count():
                item = row["layout"].takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
            self.rows_layout.removeItem(row["layout"])
        self._rows = []

        for rule in rules:
            self._add_row(rule)

    @staticmethod
    def _rules_from_json_payload(payload: Any) -> list[PeakTagRule]:
        if not isinstance(payload, dict):
            raise ValueError("JSON root must be an object.")

        source = payload.get("peak_tagging") if isinstance(payload.get("peak_tagging"), dict) else payload
        windows = source.get("windows")
        if not isinstance(windows, list):
            windows = source.get("peak_groups")
        if not isinstance(windows, list):
            windows = source.get("peak_tags")
        if not isinstance(windows, list):
            raise ValueError("Peak-tag JSON must contain a windows/peak_groups/peak_tags list.")

        rules: list[PeakTagRule] = []
        for window in windows:
            if not isinstance(window, dict):
                continue

            name = str(window.get("name", "")).strip()
            min_location_raw = window.get("min_location", window.get("min_peak_location"))
            max_location_raw = window.get("max_location", window.get("max_peak_location"))
            if not name or min_location_raw is None or max_location_raw is None:
                continue

            rules.append(
                PeakTagRule(
                    name=name,
                    min_location=float(min_location_raw),
                    max_location=float(max_location_raw),
                )
            )

        return rules


class PipelineTab(QWidget):
    """Pipeline configuration and launch tab.

    Provides controls for input selection, source format, analysis mode,
    preprocessing configuration, and visualization flags.  Emits
    :attr:`runRequested` when the user clicks **Run Full Pipeline**;
    the parent window handles actual subprocess spawning.

    Signals:
        runRequested (PipelineRunRequest): Fired when the user initiates
            a pipeline run.  The signal carries a snapshot of all
            current UI settings.
    """

    runRequested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._process: QProcess | None = None
        self._preprocess_settings = PreprocessSettings()
        self._peak_tagging_enabled = False
        self._peak_tag_rules: list[PeakTagRule] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        title = QLabel("Pipeline")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        input_card = self._make_card()
        input_layout = QVBoxLayout(input_card)
        input_layout.setContentsMargins(16, 16, 16, 16)
        input_layout.setSpacing(12)

        folder_label = QLabel("Input path")
        folder_label.setObjectName("sectionTitle")
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText(r"Select input path")
        self.folder_button = QPushButton("Browse")
        self.folder_button.clicked.connect(self._choose_folder)

        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(self.folder_button)
        input_layout.addWidget(folder_label)
        input_layout.addLayout(folder_row)

        source_label = QLabel("Input source")
        source_label.setObjectName("sectionTitle")
        self.input_source_combo = QComboBox()
        self.input_source_combo.addItem("Legacy CSV", "legacy_csv")
        self.input_source_combo.addItem("Converted JSON", "json")
        self.input_source_combo.addItem("Direct pssession", "pssession")
        self.input_source_combo.currentIndexChanged.connect(self._refresh_input_path_hint)
        input_layout.addWidget(source_label)
        input_layout.addWidget(self.input_source_combo)

        mode_label = QLabel("Analysis mode")
        mode_label.setObjectName("sectionTitle")
        input_layout.addWidget(mode_label)
        self.single_mode = QRadioButton("Single measurement")
        self.batch_mode = QRadioButton("Batch analysis")
        self.single_mode.setChecked(True)
        input_layout.addWidget(self.single_mode)
        input_layout.addWidget(self.batch_mode)

        preprocess_label = QLabel("Preprocessing parameters")
        preprocess_label.setObjectName("sectionTitle")
        input_layout.addWidget(preprocess_label)

        preprocess_row = QHBoxLayout()
        self.preprocess_button = QPushButton("Configure Preprocessing...")
        self.preprocess_button.clicked.connect(self._open_preprocess_settings)
        preprocess_row.addWidget(self.preprocess_button)
        self.preprocess_load_button = QPushButton("Load From JSON...")
        self.preprocess_load_button.clicked.connect(self._load_preprocess_from_json)
        preprocess_row.addWidget(self.preprocess_load_button)
        preprocess_row.addStretch(1)
        input_layout.addLayout(preprocess_row)

        self.preprocess_summary = QLabel("")
        self.preprocess_summary.setObjectName("subtleBody")
        self.preprocess_summary.setWordWrap(True)
        input_layout.addWidget(self.preprocess_summary)
        self._refresh_preprocess_summary()

        peak_tag_title = QLabel("Peak tagging")
        peak_tag_title.setObjectName("sectionTitle")
        input_layout.addWidget(peak_tag_title)

        self.peak_tagging_check = QCheckBox("Enable peak tagging")
        self.peak_tagging_check.setChecked(self._peak_tagging_enabled)
        self.peak_tagging_check.toggled.connect(self._on_peak_tagging_toggled)
        input_layout.addWidget(self.peak_tagging_check)

        peak_tag_row = QHBoxLayout()
        self.peak_tag_button = QPushButton("Set Peak Tags")
        self.peak_tag_button.clicked.connect(self._open_peak_tagging_settings)
        peak_tag_row.addWidget(self.peak_tag_button)
        peak_tag_row.addStretch(1)
        input_layout.addLayout(peak_tag_row)

        self.peak_tag_summary = QLabel("")
        self.peak_tag_summary.setObjectName("subtleBody")
        self.peak_tag_summary.setWordWrap(True)
        input_layout.addWidget(self.peak_tag_summary)
        self._refresh_peak_tag_summary()

        viz_card = self._make_card()
        viz_layout = QVBoxLayout(viz_card)
        viz_layout.setContentsMargins(16, 16, 16, 16)
        viz_layout.setSpacing(10)

        viz_title = QLabel("Visualization options")
        viz_title.setObjectName("sectionTitle")
        viz_layout.addWidget(viz_title)

        self.drift_2d_check = QCheckBox("2D peak-coordinate drift")
        self.drift_1d_check = QCheckBox("1D peak-coordinate drift")
        self.overlay_check = QCheckBox("Overlay tagged sweeps")
        self.preprocessing_overview_check = QCheckBox("Preprocessing overview (raw / smoothed / baseline)")
        self.drift_2d_check.setChecked(True)
        self.drift_1d_check.setChecked(True)
        self.overlay_check.setChecked(True)
        self.preprocessing_overview_check.setChecked(True)
        viz_layout.addWidget(self.drift_2d_check)
        viz_layout.addWidget(self.drift_1d_check)
        viz_layout.addWidget(self.overlay_check)
        viz_layout.addWidget(self.preprocessing_overview_check)

        top_cards_row = QHBoxLayout()
        top_cards_row.setSpacing(12)
        top_cards_row.addWidget(input_card, 1)
        top_cards_row.addWidget(viz_card, 1)

        layout.addLayout(top_cards_row)

        action_row = QHBoxLayout()
        self.run_button = QPushButton("Run Full Pipeline")
        self.run_button.clicked.connect(self._run_pipeline)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self._clear_form)
        action_row.addWidget(self.run_button)
        action_row.addWidget(self.clear_button)
        action_row.addStretch(1)
        layout.addLayout(action_row)

        self.status_label = QLabel("Ready.")
        self.status_label.setObjectName("subtleBody")
        layout.addWidget(self.status_label)

        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setPlaceholderText("Run output will appear here.")
        layout.addWidget(self.log_output, 1)

    def request_summary(self) -> PipelineRunRequest:
        """Collect the current UI state into a :class:`PipelineRunRequest`.

        Returns:
            PipelineRunRequest: Snapshot of all current tab settings.
        """
        return PipelineRunRequest(
            input_folder=self.folder_edit.text().strip(),
            input_source=str(self.input_source_combo.currentData()),
            analysis_mode="single" if self.single_mode.isChecked() else "batch",
            cut_start_points=self._preprocess_settings.cut_start_points,
            cut_end_points=self._preprocess_settings.cut_end_points,
            post_cut_start_points=self._preprocess_settings.post_cut_start_points,
            post_cut_end_points=self._preprocess_settings.post_cut_end_points,
            smooth_window_length=self._preprocess_settings.smooth_window_length,
            smooth_polyorder=self._preprocess_settings.smooth_polyorder,
            baseline_algo=self._preprocess_settings.baseline_algo,
            baseline_snip_expected_fwhm=self._preprocess_settings.baseline_snip_expected_fwhm,
            baseline_rolling_ball_half_window=self._preprocess_settings.baseline_rolling_ball_half_window,
            baseline_moving_average_window_size=self._preprocess_settings.baseline_moving_average_window_size,
            baseline_moving_average_forward=self._preprocess_settings.baseline_moving_average_forward,
            baseline_moving_average_max_iter=self._preprocess_settings.baseline_moving_average_max_iter,
            drift_2d=self.drift_2d_check.isChecked(),
            drift_1d=self.drift_1d_check.isChecked(),
            overlay_scans=self.overlay_check.isChecked(),
            preprocessing_overview=self.preprocessing_overview_check.isChecked(),
            peak_tagging_enabled=self._peak_tagging_enabled,
            peak_tag_windows=self._peak_rules_to_payload(self._peak_tag_rules),
        )

    def _choose_folder(self) -> None:
        """Open a source-appropriate file/folder picker and populate the path field.

        * **Legacy CSV** always shows a folder picker.
        * **JSON / pssession single mode** shows a file picker filtered
          to the relevant extension.
        * **Any source in batch mode** shows a folder picker.
        """
        source = str(self.input_source_combo.currentData())
        single_mode = self.single_mode.isChecked()

        if source == "legacy_csv" or not single_mode:
            selected = QFileDialog.getExistingDirectory(self, "Select input folder")
            if selected:
                self.folder_edit.setText(selected)
                self.status_label.setText(f"Selected folder: {selected}")
            return

        if source == "json":
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select converted JSON file",
                "",
                "JSON files (*.json);;All files (*.*)",
            )
            if file_path:
                self.folder_edit.setText(file_path)
                self.status_label.setText(f"Selected file: {file_path}")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select pssession file",
            "",
            "PSSession files (*.pssession);;All files (*.*)",
        )
        if file_path:
            self.folder_edit.setText(file_path)
            self.status_label.setText(f"Selected file: {file_path}")

    def _clear_form(self) -> None:
        self.folder_edit.clear()
        self.input_source_combo.setCurrentIndex(0)
        self.single_mode.setChecked(True)
        self._preprocess_settings = PreprocessSettings()
        self._peak_tagging_enabled = False
        self._peak_tag_rules = []
        self._refresh_preprocess_summary()
        self.peak_tagging_check.setChecked(False)
        self._refresh_peak_tag_summary()
        self._refresh_input_path_hint()
        self.drift_2d_check.setChecked(True)
        self.drift_1d_check.setChecked(True)
        self.overlay_check.setChecked(True)
        self.preprocessing_overview_check.setChecked(True)
        self.status_label.setText("Ready.")
        self.log_output.clear()

    def _run_pipeline(self) -> None:
        request = self.request_summary()
        self.runRequested.emit(request)

    def _refresh_input_path_hint(self) -> None:
        source = str(self.input_source_combo.currentData())
        if source == "legacy_csv":
            self.folder_edit.setPlaceholderText("Select a CSV measurement folder (single) or folder of measurement folders (batch)")
            return

        if source == "json":
            self.folder_edit.setPlaceholderText("Single: one JSON file. Batch: folder of JSON files")
            return

        self.folder_edit.setPlaceholderText("Single: one .pssession file. Batch: folder of .pssession files")

    def _open_preprocess_settings(self) -> None:
        dialog = PreprocessSettingsDialog(self._preprocess_settings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._preprocess_settings = dialog.settings()
            self._refresh_preprocess_summary()

    def _load_preprocess_from_json(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Preprocessing Settings JSON",
            "",
            "JSON files (*.json);;All files (*.*)",
        )
        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            self._preprocess_settings = self._settings_from_json_payload(payload, self._preprocess_settings)
            peak_enabled, peak_rules = self._peak_settings_from_json_payload(
                payload,
                self._peak_tagging_enabled,
                self._peak_tag_rules,
            )
            self._peak_tagging_enabled = peak_enabled
            self._peak_tag_rules = peak_rules
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Preprocessing JSON", str(exc))
            return

        self._refresh_preprocess_summary()
        self.peak_tagging_check.setChecked(self._peak_tagging_enabled)
        self._refresh_peak_tag_summary()
        self.status_label.setText(f"Loaded preprocessing settings from: {file_path}")

    def _settings_from_json_payload(
        self,
        payload: Any,
        current: PreprocessSettings,
    ) -> PreprocessSettings:
        if not isinstance(payload, dict):
            raise ValueError("JSON root must be an object.")

        source = payload
        nested = payload.get("preprocess")
        if isinstance(nested, dict):
            source = nested

        def pick(*keys: str):
            for key in keys:
                if key in source:
                    return source[key]
            return None

        cut_start_value = pick(
            "cut_start_points",
            "cut_start",
            "cut_beginning_points",
            "cut_leading_points",
            "cutoff_points",
        )
        cut_end_value = pick("cut_end_points", "cut_end", "cut_trailing_points")
        post_cut_start_value = pick(
            "post_cut_start_points",
            "extract_cut_start_points",
            "peak_cut_start_points",
            "postprocess_cut_start_points",
        )
        post_cut_end_value = pick(
            "post_cut_end_points",
            "extract_cut_end_points",
            "peak_cut_end_points",
            "postprocess_cut_end_points",
        )
        smooth_window_value = pick(
            "smooth_window_length",
            "savgol_window_length",
            "smoothing_window_length",
            "window_length",
        )
        smooth_polyorder_value = pick(
            "smooth_polyorder",
            "savgol_polyorder",
            "smoothing_polyorder",
            "polyorder",
        )
        baseline_source = source.get("baseline") if isinstance(source.get("baseline"), dict) else None
        baseline_algo_value = pick(
            "baseline_algo",
            "baseline_algorithm",
            "baseline_method",
            "algorithm",
        )
        if baseline_algo_value is None and isinstance(baseline_source, dict):
            baseline_algo_value = baseline_source.get("algo", baseline_source.get("algorithm"))
        if isinstance(baseline_algo_value, str) and baseline_algo_value.strip().lower() == "mor":
            baseline_algo_value = "rolling_ball"
        baseline_algo = current.baseline_algo if baseline_algo_value is None else str(baseline_algo_value).strip().lower()
        if baseline_algo not in {"snip", "rolling_ball", "moving_average"}:
            baseline_algo = current.baseline_algo

        snip_source = baseline_source.get("snip") if isinstance(baseline_source, dict) and isinstance(baseline_source.get("snip"), dict) else None
        moving_average_source = (
            baseline_source.get("moving_average")
            if isinstance(baseline_source, dict) and isinstance(baseline_source.get("moving_average"), dict)
            else None
        )

        baseline_snip_fwhm_value = None
        baseline_rolling_ball_half_window_value = None
        baseline_ma_window_value = None
        baseline_ma_forward_value = None
        baseline_ma_max_iter_value = None

        if snip_source is not None:
            baseline_snip_fwhm_value = snip_source.get("baseline_expected_fwhm", snip_source.get("expected_fwhm"))
        else:
            baseline_snip_fwhm_value = pick("baseline_snip_expected_fwhm", "baseline_expected_fwhm", "expected_fwhm", "baseline_fwhm")

        rolling_ball_source = baseline_source.get("rolling_ball") if isinstance(baseline_source, dict) and isinstance(baseline_source.get("rolling_ball"), dict) else None
        mor_source = baseline_source.get("mor") if isinstance(baseline_source, dict) and isinstance(baseline_source.get("mor"), dict) else None
        if rolling_ball_source is not None:
            baseline_rolling_ball_half_window_value = rolling_ball_source.get("half_window")
        elif mor_source is not None:
            baseline_rolling_ball_half_window_value = mor_source.get("half_window")
        else:
            baseline_rolling_ball_half_window_value = pick(
                "baseline_rolling_ball_half_window",
                "rolling_ball_half_window",
                "baseline_mor_half_window",
                "mor_half_window",
            )

        if moving_average_source is not None:
            baseline_ma_window_value = moving_average_source.get("window_size", 10)
            baseline_ma_forward_value = moving_average_source.get("forward")
            baseline_ma_max_iter_value = moving_average_source.get("max_iter")
        else:
            baseline_ma_window_value = pick(
                "baseline_moving_average_window_size",
                "moving_average_window_size",
                "moving_average_window",
            )
            baseline_ma_forward_value = pick("baseline_moving_average_forward", "moving_average_forward")
            baseline_ma_max_iter_value = pick("baseline_moving_average_max_iter", "moving_average_max_iter")

        cut_start = current.cut_start_points if cut_start_value is None else max(0, int(cut_start_value))
        cut_end = current.cut_end_points if cut_end_value is None else max(0, int(cut_end_value))
        post_cut_start = (
            current.post_cut_start_points
            if post_cut_start_value is None
            else max(0, int(post_cut_start_value))
        )
        post_cut_end = (
            current.post_cut_end_points
            if post_cut_end_value is None
            else max(0, int(post_cut_end_value))
        )
        smooth_window = (
            current.smooth_window_length if smooth_window_value is None else max(3, int(smooth_window_value))
        )
        if smooth_window % 2 == 0:
            smooth_window += 1

        smooth_polyorder = (
            current.smooth_polyorder if smooth_polyorder_value is None else max(1, int(smooth_polyorder_value))
        )
        if smooth_polyorder >= smooth_window:
            smooth_polyorder = smooth_window - 1

        baseline_snip_fwhm = (
            current.baseline_snip_expected_fwhm
            if baseline_snip_fwhm_value is None
            else max(1, int(baseline_snip_fwhm_value))
        )
        baseline_ma_window = (
            current.baseline_moving_average_window_size
            if baseline_ma_window_value is None
            else max(1, int(baseline_ma_window_value))
        )
        baseline_rolling_ball_half_window = (
            current.baseline_rolling_ball_half_window
            if baseline_rolling_ball_half_window_value is None
            else max(0, int(baseline_rolling_ball_half_window_value))
        )
        baseline_ma_forward = (
            current.baseline_moving_average_forward
            if baseline_ma_forward_value is None
            else self._coerce_json_bool(baseline_ma_forward_value)
        )
        baseline_ma_max_iter = (
            current.baseline_moving_average_max_iter
            if baseline_ma_max_iter_value is None
            else max(1, int(baseline_ma_max_iter_value))
        )

        return PreprocessSettings(
            cut_start_points=cut_start,
            cut_end_points=cut_end,
            post_cut_start_points=post_cut_start,
            post_cut_end_points=post_cut_end,
            smooth_window_length=smooth_window,
            smooth_polyorder=smooth_polyorder,
            baseline_algo=baseline_algo,
            baseline_snip_expected_fwhm=baseline_snip_fwhm,
            baseline_rolling_ball_half_window=baseline_rolling_ball_half_window,
            baseline_moving_average_window_size=baseline_ma_window,
            baseline_moving_average_forward=baseline_ma_forward,
            baseline_moving_average_max_iter=baseline_ma_max_iter,
        )

    def _coerce_json_bool(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes", "y", "on"}:
                return True
            if normalized in {"false", "0", "no", "n", "off"}:
                return False
        if isinstance(value, (int, float)):
            return bool(value)
        raise ValueError(f"Could not interpret boolean value: {value!r}")

    def _refresh_preprocess_summary(self) -> None:
        settings = self._preprocess_settings
        if settings.baseline_algo == "moving_average":
            baseline_summary = "Baseline(moving_average window/forward/max_iter): {}/{}/{}".format(
                settings.baseline_moving_average_window_size,
                settings.baseline_moving_average_forward,
                settings.baseline_moving_average_max_iter,
            )
        elif settings.baseline_algo == "rolling_ball":
            baseline_summary = "Baseline(rolling_ball half_window): {}".format(settings.baseline_rolling_ball_half_window)
        else:
            baseline_summary = "Baseline(snip FWHM): {}".format(settings.baseline_snip_expected_fwhm)

        self.preprocess_summary.setText(
            "Cut(start/end): {}/{} points | Post-cut(start/end): {}/{} points | Savgol(window/polyorder): {}/{} | {}".format(
                settings.cut_start_points,
                settings.cut_end_points,
                settings.post_cut_start_points,
                settings.post_cut_end_points,
                settings.smooth_window_length,
                settings.smooth_polyorder,
                baseline_summary,
            )
        )

    def _on_peak_tagging_toggled(self, checked: bool) -> None:
        self._peak_tagging_enabled = bool(checked)
        self._refresh_peak_tag_summary()

    def _open_peak_tagging_settings(self) -> None:
        dialog = PeakTaggingDialog(self._peak_tag_rules, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._peak_tag_rules = dialog.rules()
            self._refresh_peak_tag_summary()

    def _refresh_peak_tag_summary(self) -> None:
        self.peak_tag_button.setVisible(self._peak_tagging_enabled)
        if not self._peak_tagging_enabled:
            self.peak_tag_summary.setText("Peak tagging is disabled.")
            return

        if not self._peak_tag_rules:
            self.peak_tag_summary.setText("Peak tagging is enabled, but no peak groups are configured yet.")
            return

        names = ", ".join(rule.name for rule in self._peak_tag_rules)
        self.peak_tag_summary.setText(
            f"Peak tagging enabled with {len(self._peak_tag_rules)} group(s): {names}"
        )

    def _peak_settings_from_json_payload(
        self,
        payload: Any,
        current_enabled: bool,
        current_rules: list[PeakTagRule],
    ) -> tuple[bool, list[PeakTagRule]]:
        if not isinstance(payload, dict):
            raise ValueError("JSON root must be an object.")

        source = payload.get("peak_tagging") if isinstance(payload.get("peak_tagging"), dict) else payload
        enabled_value = source.get("enabled")

        windows_raw = source.get("windows")
        if not isinstance(windows_raw, list):
            windows_raw = source.get("peak_groups")
        if not isinstance(windows_raw, list):
            windows_raw = source.get("peak_tags")

        enabled = current_enabled if enabled_value is None else self._coerce_json_bool(enabled_value)
        if not isinstance(windows_raw, list):
            return enabled, current_rules

        rules: list[PeakTagRule] = []
        for window in windows_raw:
            if not isinstance(window, dict):
                continue
            name = str(window.get("name", "")).strip()
            min_location_raw = window.get("min_location", window.get("min_peak_location"))
            max_location_raw = window.get("max_location", window.get("max_peak_location"))
            if not name or min_location_raw is None or max_location_raw is None:
                continue
            rules.append(
                PeakTagRule(
                    name=name,
                    min_location=float(min_location_raw),
                    max_location=float(max_location_raw),
                )
            )

        return enabled, rules

    @staticmethod
    def _peak_rules_to_payload(rules: list[PeakTagRule]) -> list[dict[str, float | str]]:
        return [
            {
                "name": rule.name,
                "min_location": float(rule.min_location),
                "max_location": float(rule.max_location),
            }
            for rule in rules
        ]

    def _make_card(self) -> QFrame:
        card = QFrame(self)
        card.setObjectName("card")
        card.setFrameShape(QFrame.Shape.StyledPanel)
        return card

    def append_log(self, text: str) -> None:
        """Append process output to the visible log."""
        if text:
            self.log_output.appendPlainText(text.rstrip())

    def set_status_message(self, text: str) -> None:
        """Set the status banner text shown beneath the controls."""
        self.status_label.setText(text)

    def set_running_state(self, running: bool) -> None:
        """Update button state while a pipeline process is active."""
        self.run_button.setEnabled(not running)
        self.folder_button.setEnabled(not running)
        self.preprocess_button.setEnabled(not running)
        self.preprocess_load_button.setEnabled(not running)
        self.peak_tagging_check.setEnabled(not running)
        self.peak_tag_button.setEnabled(not running)
        self.clear_button.setEnabled(not running)
        self.set_status_message("Running..." if running else "Ready.")

"""Calibrator tab for the AnaSens2 Qt GUI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.stats import gaussian_kde, kurtosis, norm, skew

from anasens.calibrator.calibrator import DataTableCalibrator, MeasurementObjectCalibrator
from anasens.calibrator.data_loader import (
    load_data_table,
    load_measurement_objects,
    save_measurement_objects,
)
from anasens.calibrator.models import (
    CalibrationRequest,
    MeasurementObject,
)
from anasens.interfaces.gui_views.pipeline_tab import PeakTagRule, PeakTaggingDialog


class CalibratorTab(QWidget):
    """Calibrate extracted peak-height parameters against a co-measured control."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dataframe: pd.DataFrame | None = None
        self._measurements: list[MeasurementObject] = []
        self._mode: str = "data_table"
        self._match_filters: list[str] = []
        self._peak_tag_rules: list[PeakTagRule] = []
        self._last_result: pd.DataFrame | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(18, 18, 18, 18)
        root_layout.setSpacing(12)

        title = QLabel("Calibrator")
        title.setObjectName("sectionTitle")
        root_layout.addWidget(title)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # ── Left panel: controls ──────────────────────────────────────────────
        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setMinimumWidth(340)
        controls_scroll.setMaximumWidth(420)

        controls_widget = QWidget()
        controls_layout = QVBoxLayout(controls_widget)
        controls_layout.setSpacing(10)
        controls_layout.setContentsMargins(8, 8, 8, 8)

        # Mode
        mode_card = self._make_card()
        mode_layout = QVBoxLayout(mode_card)
        mode_layout.addWidget(self._section_label("Data source"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["CSV data table", "Measurement objects (pickles)"])
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_layout.addWidget(self._mode_combo)
        self._load_button = QPushButton("Load data")
        self._load_button.clicked.connect(self._load_data)
        mode_layout.addWidget(self._load_button)
        self._load_status = QLabel("No data loaded")
        self._load_status.setWordWrap(True)
        mode_layout.addWidget(self._load_status)
        controls_layout.addWidget(mode_card)

        # Calibration method
        method_card = self._make_card()
        method_layout = QVBoxLayout(method_card)
        method_layout.addWidget(self._section_label("Calibration method"))
        self._method_combo = QComboBox()
        self._method_combo.addItems(["subcal (subtraction)", "divcal (division)"])
        method_layout.addWidget(self._method_combo)
        controls_layout.addWidget(method_card)

        # Analyte / Control labels
        labels_card = self._make_card()
        labels_layout = QVBoxLayout(labels_card)
        labels_layout.addWidget(self._section_label("Grouping"))

        group_row = QHBoxLayout()
        group_row.addWidget(QLabel("Filter column"))
        self._group_column_combo = QComboBox()
        self._group_column_combo.currentIndexChanged.connect(self._on_group_column_changed)
        group_row.addWidget(self._group_column_combo, 1)
        labels_layout.addLayout(group_row)

        analyte_row = QHBoxLayout()
        analyte_row.addWidget(QLabel("Analyte"))
        self._analyte_combo = QComboBox()
        self._analyte_combo.setMinimumWidth(120)
        analyte_row.addWidget(self._analyte_combo, 1)
        labels_layout.addLayout(analyte_row)

        control_row = QHBoxLayout()
        control_row.addWidget(QLabel("Control"))
        self._control_combo = QComboBox()
        self._control_combo.setMinimumWidth(120)
        control_row.addWidget(self._control_combo, 1)
        labels_layout.addLayout(control_row)

        peak_height_row = QHBoxLayout()
        peak_height_row.addWidget(QLabel("Peak-height column"))
        self._peak_height_column_combo = QComboBox()
        self._peak_height_column_combo.setMinimumWidth(140)
        self._peak_height_column_combo.currentIndexChanged.connect(self._on_peak_height_column_changed)
        peak_height_row.addWidget(self._peak_height_column_combo, 1)
        labels_layout.addLayout(peak_height_row)
        controls_layout.addWidget(labels_card)

        # Peak tagging
        peak_tag_card = self._make_card()
        peak_tag_layout = QVBoxLayout(peak_tag_card)
        peak_tag_layout.addWidget(self._section_label("Peak tagging"))

        peak_column_row = QHBoxLayout()
        peak_column_row.addWidget(QLabel("Peak-location column"))
        self._peak_location_column_combo = QComboBox()
        self._peak_location_column_combo.setMinimumWidth(140)
        peak_column_row.addWidget(self._peak_location_column_combo, 1)
        peak_tag_layout.addLayout(peak_column_row)

        self._set_peak_tags_button = QPushButton("Set Peak Tags")
        self._set_peak_tags_button.clicked.connect(self._open_peak_tagging_dialog)
        peak_tag_layout.addWidget(self._set_peak_tags_button)

        self._peak_tag_status = QLabel("No peak tags configured.")
        self._peak_tag_status.setWordWrap(True)
        peak_tag_layout.addWidget(self._peak_tag_status)

        peak_tag_note = QLabel("*Only needed if peaks are not pre-tagged")
        peak_tag_note.setWordWrap(True)
        peak_tag_note.setStyleSheet("color: #6f6f6f; font-size: 11px; font-style: italic;")
        peak_tag_layout.addWidget(peak_tag_note)
        controls_layout.addWidget(peak_tag_card)

        # Match filters
        filters_card = self._make_card()
        filters_layout = QVBoxLayout(filters_card)
        filters_layout.addWidget(self._section_label("Match filters (optional)"))
        self._filter_list_widget = QWidget()
        self._filter_list_layout = QVBoxLayout(self._filter_list_widget)
        self._filter_list_layout.setContentsMargins(0, 0, 0, 0)
        self._filter_list_layout.setSpacing(4)
        filters_layout.addWidget(self._filter_list_widget)

        add_filter_row = QHBoxLayout()
        self._filter_column_combo = QComboBox()
        add_filter_row.addWidget(self._filter_column_combo, 1)
        add_btn = QPushButton("Add filter")
        add_btn.clicked.connect(self._add_filter)
        add_filter_row.addWidget(add_btn)
        filters_layout.addLayout(add_filter_row)

        clear_filters_btn = QPushButton("Clear all filters")
        clear_filters_btn.clicked.connect(self._clear_filters)
        filters_layout.addWidget(clear_filters_btn)
        controls_layout.addWidget(filters_card)

        # Action buttons
        run_btn = QPushButton("Run Calibration")
        run_btn.clicked.connect(self._run_calibration)
        controls_layout.addWidget(run_btn)

        self._finalize_btn = QPushButton("Finalize && Save to Pickles")
        self._finalize_btn.setEnabled(False)
        self._finalize_btn.clicked.connect(self._finalize_and_save)
        controls_layout.addWidget(self._finalize_btn)

        export_btn = QPushButton("Export Result to CSV")
        export_btn.clicked.connect(self._export_result)
        controls_layout.addWidget(export_btn)

        density_card = self._make_card()
        density_layout = QVBoxLayout(density_card)
        density_layout.addWidget(self._section_label("Peak density"))

        density_column_row = QHBoxLayout()
        density_column_row.addWidget(QLabel("Numeric column"))
        self._density_column_combo = QComboBox()
        self._density_column_combo.setMinimumWidth(140)
        self._density_column_combo.currentIndexChanged.connect(self._on_density_value_column_changed)
        density_column_row.addWidget(self._density_column_combo, 1)
        density_layout.addLayout(density_column_row)

        density_group_row = QHBoxLayout()
        density_group_row.addWidget(QLabel("Group by filter"))
        self._density_group_by_combo = QComboBox()
        self._density_group_by_combo.setMinimumWidth(140)
        density_group_row.addWidget(self._density_group_by_combo, 1)
        density_layout.addLayout(density_group_row)

        self._view_peak_density_button = QPushButton("View Peak Density")
        self._view_peak_density_button.setEnabled(False)
        self._view_peak_density_button.clicked.connect(self._view_peak_density)
        density_layout.addWidget(self._view_peak_density_button)

        controls_layout.addWidget(density_card)

        controls_layout.addStretch(1)
        controls_scroll.setWidget(controls_widget)
        splitter.addWidget(controls_scroll)

        # ── Right panel: preview + log ────────────────────────────────────────
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        preview_label = QLabel("Result preview")
        preview_label.setObjectName("sectionTitle")
        right_layout.addWidget(preview_label)

        self._result_table = QTableWidget()
        self._result_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._result_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        right_layout.addWidget(self._result_table, 2)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("Status messages appear here.")
        self._log.setMaximumHeight(140)
        right_layout.addWidget(self._log)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root_layout.addWidget(splitter, 1)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _make_card(self) -> QFrame:
        card = QFrame(self)
        card.setObjectName("card")
        return card

    def _section_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionTitle")
        return label

    def _log_message(self, text: str) -> None:
        self._log.appendPlainText(text)

    def _on_mode_changed(self) -> None:
        self._mode = "data_table" if self._mode_combo.currentIndex() == 0 else "measurement_objects"
        self._finalize_btn.setEnabled(False)
        self._view_peak_density_button.setEnabled(False)
        self._density_column_combo.clear()
        self._density_group_by_combo.clear()
        self._last_result = None
        dataframe = self._active_dataframe()
        if dataframe is None:
            self._peak_location_column_combo.clear()
            self._peak_height_column_combo.clear()
        else:
            self._populate_peak_location_columns(dataframe)
            self._populate_peak_height_columns(dataframe)

    def _load_data(self) -> None:
        self._last_result = None
        self._density_column_combo.clear()
        self._density_group_by_combo.clear()
        self._view_peak_density_button.setEnabled(False)
        if self._mode == "data_table":
            path, _ = QFileDialog.getOpenFileName(
                self, "Select CSV data table", "", "CSV files (*.csv)"
            )
            if not path:
                return
            try:
                self._dataframe = load_data_table(Path(path))
                self._populate_group_columns(self._dataframe)
                self._populate_filter_columns(self._dataframe)
                self._populate_peak_location_columns(self._dataframe)
                self._populate_peak_height_columns(self._dataframe)
                self._load_status.setText(f"Loaded: {Path(path).name}")
                self._log_message(f"Loaded CSV: {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Load failed", str(exc))
        else:
            folder = QFileDialog.getExistingDirectory(
                self, "Select parent directory with measurement subfolders"
            )
            if not folder:
                return
            try:
                self._measurements = load_measurement_objects(Path(folder))
                first_df = self._measurements[0].extracted_parameters
                self._populate_group_columns(first_df)
                self._populate_filter_columns(first_df)
                self._populate_peak_location_columns(first_df)
                self._populate_peak_height_columns(first_df)
                count = len(self._measurements)
                self._load_status.setText(f"Loaded {count} measurement objects")
                self._log_message(f"Loaded {count} measurement objects from: {folder}")
            except Exception as exc:
                QMessageBox.critical(self, "Load failed", str(exc))

    def _populate_peak_height_columns(self, dataframe: pd.DataFrame) -> None:
        current = self._peak_height_column_combo.currentText()
        numeric_columns = [
            column for column in dataframe.columns
            if self._column_is_numeric(dataframe, column)
        ]
        self._peak_height_column_combo.clear()
        self._peak_height_column_combo.addItems(numeric_columns)

        if current and current in numeric_columns:
            self._peak_height_column_combo.setCurrentText(current)
            return
        if "peak_heights" in numeric_columns:
            self._peak_height_column_combo.setCurrentText("peak_heights")

    def _populate_peak_location_columns(self, dataframe: pd.DataFrame) -> None:
        current = self._peak_location_column_combo.currentText()
        numeric_columns = [
            column for column in dataframe.columns
            if self._column_is_numeric(dataframe, column)
        ]
        self._peak_location_column_combo.clear()
        self._peak_location_column_combo.addItems(numeric_columns)
        if current and current in numeric_columns:
            self._peak_location_column_combo.setCurrentText(current)
        elif "peak_potentials" in numeric_columns:
            self._peak_location_column_combo.setCurrentText("peak_potentials")

    @staticmethod
    def _column_is_numeric(dataframe: pd.DataFrame, column: str) -> bool:
        if column not in dataframe.columns:
            return False
        series = dataframe[column]
        non_null = series.dropna()
        if non_null.empty:
            return False
        coerced = pd.to_numeric(non_null, errors="coerce")
        return bool(coerced.notna().all())

    def _populate_group_columns(self, dataframe: pd.DataFrame) -> None:
        current = self._group_column_combo.currentText()
        candidate_columns = [column for column in dataframe.columns if dataframe[column].dropna().nunique() > 0]
        self._group_column_combo.blockSignals(True)
        self._group_column_combo.clear()
        self._group_column_combo.addItems(candidate_columns)
        if current and current in candidate_columns:
            self._group_column_combo.setCurrentText(current)
        elif "Label" in candidate_columns:
            self._group_column_combo.setCurrentText("Label")
        self._group_column_combo.blockSignals(False)
        self._on_group_column_changed()

    def _on_group_column_changed(self) -> None:
        self._refresh_group_values()
        dataframe = self._active_dataframe()
        if dataframe is not None:
            self._populate_filter_columns(dataframe)
        self._match_filters = [
            column for column in self._match_filters if column != self._group_column_combo.currentText()
        ]
        self._rebuild_filter_chips()

    def _refresh_group_values(self) -> None:
        group_column = self._group_column_combo.currentText()
        values = self._group_column_values(group_column)
        for combo in (self._analyte_combo, self._control_combo):
            combo.clear()
            combo.addItems(values)

    def _active_dataframe(self) -> pd.DataFrame | None:
        if self._mode == "data_table":
            return self._dataframe
        if self._measurements:
            return self._measurements[0].extracted_parameters
        return None

    def _all_dataframes(self) -> list[pd.DataFrame]:
        if self._mode == "data_table":
            return [self._dataframe] if self._dataframe is not None else []
        return [measurement.extracted_parameters for measurement in self._measurements]

    def _group_column_values(self, column: str) -> list[str]:
        values: set[str] = set()
        for dataframe in self._all_dataframes():
            if column not in dataframe.columns:
                continue
            values.update(self._unique_column_values(dataframe, column))
        return sorted(values)

    @staticmethod
    def _unique_column_values(dataframe: pd.DataFrame | None, column: str) -> list[str]:
        if dataframe is None or not column or column not in dataframe.columns:
            return []
        series = dataframe[column].dropna()
        return sorted({str(value) for value in series.tolist()})

    def _populate_filter_columns(self, dataframe: pd.DataFrame) -> None:
        self._filter_column_combo.clear()
        group_column = self._group_column_combo.currentText()
        peak_height_column = self._peak_height_column_combo.currentText().strip()
        excluded = {group_column}
        if peak_height_column:
            excluded.add(peak_height_column)
        filter_columns = [column for column in dataframe.columns.tolist() if column not in excluded]
        self._filter_column_combo.addItems(filter_columns)

    def _on_peak_height_column_changed(self) -> None:
        peak_height_column = self._peak_height_column_combo.currentText().strip()
        if peak_height_column and peak_height_column in self._match_filters:
            self._match_filters = [column for column in self._match_filters if column != peak_height_column]
            self._rebuild_filter_chips()
            self._log_message(
                f"Removed match filter '{peak_height_column}' because it is selected as peak-height column."
            )
        dataframe = self._active_dataframe()
        if dataframe is not None:
            self._populate_filter_columns(dataframe)

    def _add_filter(self) -> None:
        column = self._filter_column_combo.currentText()
        if not column or column in self._match_filters:
            return
        self._match_filters.append(column)
        chip = QCheckBox(column)
        chip.setChecked(True)
        chip.stateChanged.connect(lambda _, col=column: self._remove_filter_by_name(col))
        self._filter_list_layout.addWidget(chip)
        self._log_message(f"Added match filter: {column}")

    def _remove_filter_by_name(self, column: str) -> None:
        if column in self._match_filters:
            self._match_filters.remove(column)
        for i in range(self._filter_list_layout.count()):
            widget = self._filter_list_layout.itemAt(i).widget()
            if isinstance(widget, QCheckBox) and widget.text() == column:
                widget.deleteLater()
                break

    def _clear_filters(self) -> None:
        self._match_filters.clear()
        self._rebuild_filter_chips()

    def _rebuild_filter_chips(self) -> None:
        while self._filter_list_layout.count():
            widget = self._filter_list_layout.takeAt(0).widget()
            if widget:
                widget.deleteLater()
        for column in self._match_filters:
            chip = QCheckBox(column)
            chip.setChecked(True)
            chip.stateChanged.connect(lambda _, col=column: self._remove_filter_by_name(col))
            self._filter_list_layout.addWidget(chip)

    def _open_peak_tagging_dialog(self) -> None:
        dataframe = self._active_dataframe()
        if dataframe is None:
            QMessageBox.warning(self, "No data", "Load data before configuring peak tagging.")
            return

        peak_column = self._peak_location_column_combo.currentText().strip()
        if not peak_column:
            QMessageBox.warning(
                self,
                "Missing selection",
                "Select a numeric peak-location column before setting peak tags.",
            )
            return

        dialog = PeakTaggingDialog(self._peak_tag_rules, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        try:
            rules = dialog.rules()
            self._apply_peak_tagging(peak_column, rules)
            self._peak_tag_rules = rules
            self._refresh_peak_tag_status(peak_column)
        except Exception as exc:
            QMessageBox.critical(self, "Peak tagging failed", str(exc))

    def _apply_peak_tagging(self, peak_column: str, rules: list[PeakTagRule]) -> None:
        if self._mode == "data_table":
            if self._dataframe is None:
                raise ValueError("No CSV data table is loaded.")
            self._dataframe = self._tag_dataframe(self._dataframe, peak_column, rules)
            self._show_result(self._dataframe)
            self._last_result = self._dataframe.copy()
            self._log_message(
                f"Applied peak tagging to data table using column '{peak_column}' ({len(rules)} windows)."
            )
            return

        if not self._measurements:
            raise ValueError("No measurement objects are loaded.")

        tagged_count = 0
        for measurement in self._measurements:
            measurement.extracted_parameters = self._tag_dataframe(
                measurement.extracted_parameters,
                peak_column,
                rules,
            )
            tagged_count += 1

        if self._measurements:
            self._show_result(self._measurements[0].extracted_parameters)
        self._log_message(
            f"Applied peak tagging to {tagged_count} measurement tables using column '{peak_column}' ({len(rules)} windows)."
        )

    def _tag_dataframe(
        self,
        dataframe: pd.DataFrame,
        peak_column: str,
        rules: list[PeakTagRule],
    ) -> pd.DataFrame:
        if peak_column not in dataframe.columns:
            raise ValueError(f"Column '{peak_column}' is not present in the loaded table.")
        if not self._column_is_numeric(dataframe, peak_column):
            raise ValueError(f"Column '{peak_column}' is not fully numeric.")

        tagged = dataframe.copy()
        peak_values = pd.to_numeric(tagged[peak_column], errors="coerce")
        tagged["peak_group"] = [self._assign_peak_group(value, rules) for value in peak_values]
        return tagged

    @staticmethod
    def _assign_peak_group(value: Any, rules: list[PeakTagRule]) -> str:
        if pd.isna(value):
            return ""
        x = float(value)
        if not rules:
            return ""

        candidates: list[tuple[str, float]] = []
        for rule in rules:
            lower = min(rule.min_location, rule.max_location)
            upper = max(rule.min_location, rule.max_location)
            if lower <= x <= upper:
                center = (lower + upper) / 2.0
                candidates.append((rule.name, center))

        if not candidates:
            return ""

        return min(candidates, key=lambda item: abs(x - item[1]))[0]

    def _refresh_peak_tag_status(self, peak_column: str) -> None:
        if not self._peak_tag_rules:
            self._peak_tag_status.setText("No peak tags configured.")
            return

        names = ", ".join(rule.name for rule in self._peak_tag_rules)
        self._peak_tag_status.setText(
            f"Configured {len(self._peak_tag_rules)} peak groups on column '{peak_column}': {names}"
        )

    def _build_request(self) -> CalibrationRequest:
        method_text = self._method_combo.currentText()
        method = "subcal" if "subcal" in method_text else "divcal"
        return CalibrationRequest(
            group_column=self._group_column_combo.currentText(),
            analyte_label=self._analyte_combo.currentText(),
            control_label=self._control_combo.currentText(),
            method=method,
            peak_height_column=self._peak_height_column_combo.currentText(),
            match_filters=list(self._match_filters),
        )

    def _run_calibration(self) -> None:
        request = self._build_request()
        if not request.group_column:
            QMessageBox.warning(self, "Missing selection", "Select a filter column first.")
            return
        if not request.peak_height_column:
            QMessageBox.warning(self, "Missing selection", "Select a peak-height column first.")
            return
        if not request.analyte_label or not request.control_label:
            QMessageBox.warning(self, "Missing selection", "Select analyte and control values.")
            return

        try:
            if self._mode == "data_table":
                if self._dataframe is None:
                    QMessageBox.warning(self, "No data", "Load a CSV data table first.")
                    return
                result = DataTableCalibrator().calibrate(self._dataframe, request)
                self._last_result = result.result_table
                self._finalize_btn.setEnabled(False)
            else:
                if not self._measurements:
                    QMessageBox.warning(self, "No data", "Load measurement objects first.")
                    return
                batch = MeasurementObjectCalibrator().calibrate(self._measurements, request)
                self._last_result = batch.stacked_result.result_table
                self._measurements = [
                    m for m in self._measurements if m.calibration_table is not None
                ]
                self._finalize_btn.setEnabled(True)

            self._show_result(self._last_result)
            self._populate_density_columns(self._last_result)
            self._view_peak_density_button.setEnabled(True)

            control_column = f"{request.peak_height_column}_calibrant"
            if control_column in self._last_result.columns:
                control_values = pd.to_numeric(self._last_result[control_column], errors="coerce")
                if control_values.notna().sum() == 0 and len(self._last_result) > 0:
                    self._log_message(
                        "Warning: all control values are NaN. This usually means rows are not uniquely matched "
                        "(no match or multiple matches). Adjust match filters so each analyte row maps to one control row."
                    )

            self._log_message(
                f"Calibration complete: {len(self._last_result)} rows | method={request.method}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Calibration failed", str(exc))

    def _show_result(self, table: pd.DataFrame) -> None:
        self._result_table.clear()
        self._result_table.setRowCount(len(table))
        self._result_table.setColumnCount(len(table.columns))
        self._result_table.setHorizontalHeaderLabels(table.columns.tolist())
        for row_idx, (_, row) in enumerate(table.iterrows()):
            for col_idx, value in enumerate(row):
                text = f"{value:.5g}" if isinstance(value, float) else str(value)
                self._result_table.setItem(row_idx, col_idx, QTableWidgetItem(text))

    def _populate_density_columns(self, dataframe: pd.DataFrame) -> None:
        current = self._density_column_combo.currentText()
        numeric_columns = [
            column for column in dataframe.columns if self._column_is_numeric(dataframe, column)
        ]
        self._density_column_combo.clear()
        self._density_column_combo.addItems(numeric_columns)
        if current and current in numeric_columns:
            self._density_column_combo.setCurrentText(current)
            return
        for preferred in (
            "subcal",
            "divcal",
            "peak_heights_analyte",
            "peak_heights_calibrant",
            "peak_potentials_analyte",
            "peak_potentials_calibrant",
            "peak_heights",
            "peak_potentials",
        ):
            if preferred in numeric_columns:
                self._density_column_combo.setCurrentText(preferred)
                break
        self._populate_density_group_columns(dataframe)

    def _on_density_value_column_changed(self) -> None:
        if self._last_result is not None and not self._last_result.empty:
            self._populate_density_group_columns(self._last_result)

    def _populate_density_group_columns(self, dataframe: pd.DataFrame) -> None:
        current = self._density_group_by_combo.currentData(Qt.ItemDataRole.UserRole)
        value_column = self._density_column_combo.currentText().strip()
        self._density_group_by_combo.blockSignals(True)
        self._density_group_by_combo.clear()
        self._density_group_by_combo.addItem("All rows (no grouping)", "")

        for column in dataframe.columns.tolist():
            if column == value_column:
                continue
            self._density_group_by_combo.addItem(column, column)

        if current:
            idx = self._density_group_by_combo.findData(current, Qt.ItemDataRole.UserRole)
            if idx >= 0:
                self._density_group_by_combo.setCurrentIndex(idx)
            else:
                for preferred in self._match_filters:
                    if preferred in dataframe.columns and preferred != value_column:
                        preferred_idx = self._density_group_by_combo.findData(preferred, Qt.ItemDataRole.UserRole)
                        if preferred_idx >= 0:
                            self._density_group_by_combo.setCurrentIndex(preferred_idx)
                            break

        self._density_group_by_combo.blockSignals(False)

    def _view_peak_density(self) -> None:
        if self._last_result is None or self._last_result.empty:
            QMessageBox.warning(self, "No result", "Run calibration first.")
            return

        column = self._density_column_combo.currentText().strip()
        if not column:
            QMessageBox.warning(self, "Missing selection", "Select a numeric column first.")
            return
        if column not in self._last_result.columns:
            QMessageBox.warning(self, "Missing column", f"Column '{column}' is not in the result table.")
            return

        values = pd.to_numeric(self._last_result[column], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size < 2:
            QMessageBox.warning(
                self,
                "Not enough data",
                "Need at least two numeric values to view peak density.",
            )
            return

        group_column = self._density_group_by_combo.currentData(Qt.ItemDataRole.UserRole)
        grouped_series = self._group_density_series(self._last_result, column, str(group_column or ""))
        if not grouped_series:
            QMessageBox.warning(
                self,
                "Not enough data",
                "No groups contain at least two numeric values for this column.",
            )
            return

        dialog = PeakDensityDialog(grouped_values=grouped_series, column_name=column, parent=self)
        dialog.exec()

    def _group_density_series(
        self,
        table: pd.DataFrame,
        value_column: str,
        group_column: str,
    ) -> list[tuple[str, np.ndarray]]:
        """Build grouped numeric vectors for density plotting.

        Grouping is user-selected through the density card. When no group-by
        column is selected, all valid rows are plotted as one group.
        """
        numeric_series = pd.to_numeric(table[value_column], errors="coerce")
        valid = table.loc[numeric_series.notna()].copy()
        if valid.empty:
            return []
        valid[value_column] = numeric_series.loc[valid.index].astype(float)

        if group_column:
            if group_column not in valid.columns:
                raise ValueError(f"Group-by column '{group_column}' is not in the result table.")
            grouped: list[tuple[str, np.ndarray]] = []
            for key, frame in valid.groupby(group_column, dropna=False):
                values = frame[value_column].to_numpy(dtype=float)
                if values.size < 2:
                    continue
                if pd.isna(key):
                    label = f"{group_column} = (missing)"
                else:
                    label = f"{group_column} = {key}"
                grouped.append((label, values))
            return grouped

        values = valid[value_column].to_numpy(dtype=float)
        if values.size < 2:
            return []
        return [("All rows", values)]

    def _finalize_and_save(self) -> None:
        if not self._measurements:
            QMessageBox.warning(self, "Nothing to save", "No measurement objects loaded.")
            return
        try:
            updated = save_measurement_objects(self._measurements)
            self._log_message(f"Saved calibration tables to {len(updated)} pickle files.")
            QMessageBox.information(self, "Saved", f"Updated {len(updated)} measurement pickles.")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def _export_result(self) -> None:
        if self._last_result is None or self._last_result.empty:
            QMessageBox.warning(self, "Nothing to export", "Run calibration first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export calibration result", "calibration_result.csv", "CSV files (*.csv)"
        )
        if not path:
            return
        try:
            self._last_result.to_csv(path, index=False)
            self._log_message(f"Exported to: {path}")
            QMessageBox.information(self, "Exported", f"Saved to:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))


class PeakDensityDialog(QDialog):
    """Render grouped histogram diagnostics for calibrated peak columns."""

    def __init__(
        self,
        grouped_values: list[tuple[str, np.ndarray]],
        column_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._grouped_values = [(name, np.asarray(values, dtype=float)) for name, values in grouped_values]
        self._column_name = column_name
        self._group_canvases: list[FigureCanvas] = []
        self.setWindowTitle(f"Peak Density - {column_name}")
        self.resize(1080, 720)
        self._build_ui()
        self._render_group_sections()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        self._scroll_area = QScrollArea(self)
        self._scroll_area.setWidgetResizable(True)
        self._scroll_widget = QWidget(self)
        self._scroll_layout = QVBoxLayout(self._scroll_widget)
        self._scroll_layout.setContentsMargins(8, 8, 8, 8)
        self._scroll_layout.setSpacing(12)
        self._scroll_area.setWidget(self._scroll_widget)
        layout.addWidget(self._scroll_area, 1)

        button_row = QHBoxLayout()
        button_row.addStretch(1)

        export_button = QPushButton("Export PNG")
        export_button.clicked.connect(self._export_png)
        button_row.addWidget(export_button)

        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        button_row.addWidget(close_button)

        layout.addLayout(button_row)

    @staticmethod
    def _stats(values: np.ndarray) -> dict[str, float]:
        count = values.size
        return {
            "n": float(count),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values, ddof=1)) if count > 1 else 0.0,
            "skew": float(skew(values, bias=False)) if count > 2 else float("nan"),
            "kurtosis": float(kurtosis(values, fisher=True, bias=False)) if count > 3 else float("nan"),
        }

    @staticmethod
    def _plot_group_pair(axis_left, axis_right, values: np.ndarray, column_name: str) -> tuple[list[str], list[str]]:
        stats = PeakDensityDialog._stats(values)

        if np.allclose(values.min(), values.max()):
            bins = 10
            x_grid = np.linspace(values.min() - 1.0, values.max() + 1.0, 400)
        else:
            bins = "auto"
            x_pad = 0.08 * (values.max() - values.min())
            x_grid = np.linspace(values.min() - x_pad, values.max() + x_pad, 400)

        axis_left.hist(
            values,
            bins=bins,
            density=True,
            alpha=0.45,
            color="#1f77b4",
            edgecolor="white",
            linewidth=0.8,
        )

        if values.size > 1 and not np.allclose(values.min(), values.max()):
            try:
                density = gaussian_kde(values)
                axis_left.plot(x_grid, density(x_grid), color="#ff7f0e", linewidth=2.0)
            except Exception:
                pass

        axis_left.axvline(stats["mean"], color="#d62728", linestyle="--", linewidth=2)
        axis_left.axvline(stats["median"], color="#2ca02c", linestyle=":", linewidth=2)
        axis_left.set_title(f"Distribution: {column_name}")
        axis_left.set_xlabel(column_name)
        axis_left.set_ylabel("Density")
        axis_left.grid(alpha=0.3)

        axis_right.hist(
            values,
            bins=bins,
            density=True,
            cumulative=True,
            histtype="step",
            linewidth=2,
            color="#1f77b4",
        )

        if stats["std"] > 0 and np.isfinite(stats["std"]):
            axis_right.plot(
                x_grid,
                norm.cdf(x_grid, loc=stats["mean"], scale=stats["std"]),
                color="#9467bd",
                linewidth=2,
                linestyle="--",
            )

        axis_right.set_title("Cumulative Distribution Comparison")
        axis_right.set_xlabel(column_name)
        axis_right.set_ylabel("Cumulative probability")
        axis_right.set_ylim(0, 1.02)
        axis_right.grid(alpha=0.3)

        stats_lines = [
            f"n = {int(stats['n'])}",
            f"mean = {stats['mean']:.4g}",
            f"median = {stats['median']:.4g}",
            f"std = {stats['std']:.4g}",
            f"skew = {stats['skew']:.4g}",
            f"kurtosis = {stats['kurtosis']:.4g}",
        ]
        legend_lines = [
            "Histogram (blue bars), KDE (orange line), Mean (red dashed), Median (green dotted)",
            "Cumulative histogram (blue line), Normal CDF same mean/std (purple dashed)",
        ]
        return stats_lines, legend_lines

    def _render_group_sections(self) -> None:
        while self._scroll_layout.count():
            item = self._scroll_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._group_canvases = []

        for index, (group_name, values) in enumerate(self._grouped_values, start=1):
            section = QFrame(self)
            section.setObjectName("card")
            section_layout = QVBoxLayout(section)
            section_layout.setSpacing(8)

            title = QLabel(f"Group {index}: {group_name}")
            title.setObjectName("sectionTitle")
            section_layout.addWidget(title)

            figure = Figure(figsize=(10.2, 4.2), dpi=110)
            canvas = FigureCanvas(figure)
            axis_left = figure.add_subplot(1, 2, 1)
            axis_right = figure.add_subplot(1, 2, 2)
            stats_lines, legend_lines = self._plot_group_pair(axis_left, axis_right, values, self._column_name)
            figure.tight_layout()
            self._group_canvases.append(canvas)

            stats_label = QLabel("Stats: " + " | ".join(stats_lines))
            stats_label.setWordWrap(True)
            stats_label.setStyleSheet("padding: 4px;")
            section_layout.addWidget(stats_label)
            section_layout.addWidget(canvas)

            legend_label = QLabel("Legend: " + " ".join(legend_lines))
            legend_label.setWordWrap(True)
            legend_label.setStyleSheet("padding: 4px;")
            section_layout.addWidget(legend_label)

            self._scroll_layout.addWidget(section)

        self._scroll_layout.addStretch(1)

    def _export_png(self) -> None:
        suggested_name = f"peak_density_{self._column_name}.png".replace(" ", "_")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export peak density plot",
            suggested_name,
            "PNG files (*.png)",
        )
        if not path:
            return

        output_path = Path(path)
        if output_path.suffix.lower() != ".png":
            output_path = output_path.with_suffix(".png")

        try:
            row_count = len(self._grouped_values)
            export_figure = Figure(figsize=(12, max(4.6 * row_count, 5.5)), dpi=140)
            for idx, (group_name, values) in enumerate(self._grouped_values, start=1):
                axis_left = export_figure.add_subplot(row_count, 2, (idx - 1) * 2 + 1)
                axis_right = export_figure.add_subplot(row_count, 2, (idx - 1) * 2 + 2)
                stats_lines, _ = self._plot_group_pair(axis_left, axis_right, values, self._column_name)
                axis_left.set_title(f"Group {idx}: {group_name} | " + ", ".join(stats_lines[:4]), fontsize=9)

            export_figure.tight_layout()
            export_figure.savefig(output_path, dpi=300, bbox_inches="tight")
            QMessageBox.information(self, "Exported", f"Saved plot to:\n{output_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

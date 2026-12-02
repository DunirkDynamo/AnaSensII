"""Background Lab — standalone mini-app for building synthetic test curves.

Launch from the CLI with ``anasens background_lab``.

The window lets the user compose a *background* curve from tunable
features (polynomial, asymptotic rise, sinusoid, log rise, exponential
decay/rise, optionally piecewise over x regions, plus optional Gaussian
noise) and a *signal* curve from peak features (symmetric Gaussian or
split-Gaussian skewed peaks).  Two live plots show the two components on
separate y-axes and their sum, and the design can be exported as CSV or
saved/loaded as a JSON recipe.

All curve math lives in :mod:`anasens.tuning.background_lab_models`;
this module only contains the Qt presentation layer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib import colormaps
from matplotlib.figure import Figure

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from anasens.interfaces.theme import SYNTHWAVE_STYLESHEET, SynthwaveBackdrop
from anasens.tuning.background_lab_models import (
    BACKGROUND_FEATURE_MENU,
    SIGNAL_FEATURE_MENU,
    BackgroundRegion,
    CurveRecipe,
    CustomExpressionFeature,
    Feature,
    NoiseConfig,
    PolynomialFeature,
    SinusoidFeature,
    background_summary,
    evaluate_background_components,
    peak_summary,
)

# App-specific additions to the shared synthwave theme: widget types the
# main app does not use (double spin boxes, checkboxes, menus, dialogs).
_EXTRA_STYLESHEET = """
QDoubleSpinBox {
    background: rgba(9, 8, 30, 0.9);
    border: 1px solid rgba(255, 90, 200, 0.45);
    border-radius: 10px;
    padding: 6px;
    color: #f8f1ff;
}
QDoubleSpinBox:hover { border: 1px solid rgba(72, 227, 255, 0.7); }
QDoubleSpinBox:focus { border: 1px solid #48e3ff; }
QCheckBox { color: #f5e9ff; spacing: 8px; }
QDialog { background: #120321; }
QScrollArea { border: none; background: transparent; }
QFrame#featureRow {
    background: rgba(9, 8, 30, 0.65);
    border: 1px solid rgba(124, 92, 255, 0.45);
    border-radius: 12px;
}
QMenu {
    background: #120321;
    color: #f5e9ff;
    border: 1px solid rgba(72, 227, 255, 0.55);
    padding: 6px;
}
QMenu::item { padding: 6px 18px; }
QMenu::item:selected { background: rgba(255, 90, 200, 0.35); }
"""

#: Matplotlib colors matching the synthwave palette.
_SIGNAL_COLOR = "#48e3ff"
_BACKGROUND_COLOR = "#ff5ac8"
_TOTAL_COLOR = "#ffe27a"
_AXES_FACE = "#0b081b"
_GRID_COLOR = "#7c5cff"
_TEXT_COLOR = "#d7cdf4"


def _make_double_spin(
    value: float,
    minimum: float = -1e9,
    maximum: float = 1e9,
    decimals: int = 6,
    step: float = 0.1,
) -> QDoubleSpinBox:
    """Create a consistently configured QDoubleSpinBox."""
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setValue(value)
    return spin


class FeatureRow(QFrame):
    """Editable row widget wrapping one feature instance.

    Builds one labelled QDoubleSpinBox per :class:`ParamSpec` declared by
    the feature.  Call :meth:`sync_to_feature` to push the widget values
    back into the underlying feature object before evaluation.
    """

    def __init__(self, feature: Feature, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("featureRow")
        self.feature = feature
        self._spins: dict[str, QDoubleSpinBox] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        self.title_label = QLabel(feature.display_name, self)
        self.title_label.setObjectName("subtleBody")
        layout.addWidget(self.title_label)

        form = QFormLayout()
        form.setSpacing(6)
        for spec in feature.param_specs():
            spin = _make_double_spin(
                getattr(feature, spec.key), spec.minimum, spec.maximum,
                spec.decimals, spec.step,
            )
            self._spins[spec.key] = spin
            form.addRow(QLabel(spec.label, self), spin)
        layout.addLayout(form)

    def sync_to_feature(self) -> None:
        """Write all spin-box values back into the feature instance."""
        for key, spin in self._spins.items():
            setattr(self.feature, key, float(spin.value()))


class PolynomialFeatureRow(QFrame):
    """Feature row for the polynomial: order spinner plus coefficient grid."""

    def __init__(self, feature: PolynomialFeature, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("featureRow")
        self.feature = feature
        self._coefficient_spins: list[QDoubleSpinBox] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        title = QLabel("Polynomial", self)
        title.setObjectName("subtleBody")
        layout.addWidget(title)

        order_row = QHBoxLayout()
        order_row.addWidget(QLabel("Order", self))
        self.order_spin = QSpinBox(self)
        self.order_spin.setRange(0, 8)
        self.order_spin.setValue(max(0, len(feature.coefficients) - 1))
        self.order_spin.valueChanged.connect(self._rebuild_coefficient_spins)
        order_row.addWidget(self.order_spin)
        order_row.addWidget(QLabel("shift", self))
        self.shift_spin = _make_double_spin(feature.shift, step=0.01)
        order_row.addWidget(self.shift_spin)
        order_row.addStretch(1)
        layout.addLayout(order_row)

        self._coefficients_form = QFormLayout()
        self._coefficients_form.setSpacing(6)
        layout.addLayout(self._coefficients_form)
        self._rebuild_coefficient_spins()

    def _rebuild_coefficient_spins(self) -> None:
        """Recreate coefficient spin boxes when the order changes.

        Existing coefficient values are preserved where the new order
        still has a slot for them; new slots default to zero.
        """
        old_values = [spin.value() for spin in self._coefficient_spins]
        while self._coefficients_form.rowCount() > 0:
            self._coefficients_form.removeRow(0)
        self._coefficient_spins = []

        for index in range(self.order_spin.value() + 1):
            value = old_values[index] if index < len(old_values) else 0.0
            spin = _make_double_spin(value)
            self._coefficient_spins.append(spin)
            self._coefficients_form.addRow(QLabel(f"c{index} (x^{index})", self), spin)

    def sync_to_feature(self) -> None:
        """Write the coefficient list and shift back into the feature instance."""
        self.feature.coefficients = [spin.value() for spin in self._coefficient_spins]
        self.feature.shift = float(self.shift_spin.value())


class SinusoidFeatureRow(FeatureRow):
    """Feature row for the sinusoid with a live periods-across-range hint."""

    #: Emitted when the wavelength spin changes so the window can refresh hints.
    periods_changed = Signal()

    def __init__(self, feature: SinusoidFeature, parent: QWidget | None = None) -> None:
        super().__init__(feature, parent)
        self.periods_label = QLabel("", self)
        self.periods_label.setObjectName("subtleBody")
        self.layout().addWidget(self.periods_label)
        # Keep the hint in sync while the user edits the wavelength.
        wavelength_spin = self._spins.get("wavelength")
        if wavelength_spin is not None:
            wavelength_spin.valueChanged.connect(lambda _value: self.periods_changed.emit())

    def refresh_periods(self, span: float) -> None:
        """Update the hint label for the given x span."""
        self.sync_to_feature()
        periods = self.feature.periods_over(span)
        if np.isinf(periods):
            self.periods_label.setText("wavelength must be > 0")
            return
        self.periods_label.setText(f"≈ {periods:.2f} periods across range")


class CustomExpressionRow(QFrame):
    """Feature row for the custom expression: text field + parameter table.

    Mirrors the curve fitting module's custom-model editing style: one
    line edit for the expression and an editable name/value table for the
    tunable parameters it references.
    """

    def __init__(self, feature: CustomExpressionFeature, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("featureRow")
        self.feature = feature

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        title = QLabel("Custom expression", self)
        title.setObjectName("subtleBody")
        layout.addWidget(title)

        layout.addWidget(QLabel("Expression (x is the variable)", self))
        self.expression_edit = QLineEdit(feature.expression, self)
        self.expression_edit.setPlaceholderText("e.g. A * x**2 + b * sin(x)  or  A x^{2}")
        layout.addWidget(self.expression_edit)

        shift_row = QHBoxLayout()
        shift_row.addWidget(QLabel("shift", self))
        self.shift_spin = _make_double_spin(feature.shift, step=0.01)
        shift_row.addWidget(self.shift_spin)
        shift_row.addStretch(1)
        layout.addLayout(shift_row)

        layout.addWidget(QLabel("Parameters", self))
        self._table = QTableWidget(0, 2, self)
        self._table.setHorizontalHeaderLabels(["Name", "Value"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setMaximumHeight(140)
        layout.addWidget(self._table)
        for name, value in sorted(feature.parameters.items()):
            self._append_parameter_row(name, value)

        button_row = QHBoxLayout()
        self._name_edit = QLineEdit(self)
        self._name_edit.setPlaceholderText("name")
        self._value_edit = QLineEdit(self)
        self._value_edit.setPlaceholderText("value")
        add_button = QPushButton("Add", self)
        add_button.clicked.connect(self._on_add_parameter)
        remove_button = QPushButton("Remove selected", self)
        remove_button.clicked.connect(self._on_remove_parameter)
        button_row.addWidget(self._name_edit, 1)
        button_row.addWidget(self._value_edit, 1)
        button_row.addWidget(add_button)
        button_row.addWidget(remove_button)
        layout.addLayout(button_row)

    def _append_parameter_row(self, name: str, value: float) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._table.setItem(row, 0, QTableWidgetItem(name))
        self._table.setItem(row, 1, QTableWidgetItem(f"{value:g}"))

    def _on_add_parameter(self) -> None:
        name = self._name_edit.text().strip()
        if not name:
            return
        try:
            value = float(self._value_edit.text().strip() or "1.0")
        except ValueError:
            value = 1.0
        self._append_parameter_row(name, value)
        self._name_edit.clear()
        self._value_edit.clear()

    def _on_remove_parameter(self) -> None:
        for index in sorted({i.row() for i in self._table.selectedIndexes()}, reverse=True):
            self._table.removeRow(index)

    def sync_to_feature(self) -> None:
        """Write the expression text, shift, and parameter table into the feature."""
        self.feature.expression = self.expression_edit.text()
        self.feature.shift = float(self.shift_spin.value())
        parameters: dict[str, float] = {}
        for row in range(self._table.rowCount()):
            name_item = self._table.item(row, 0)
            value_item = self._table.item(row, 1)
            name = name_item.text().strip() if name_item else ""
            if not name:
                continue
            try:
                parameters[name] = float(value_item.text()) if value_item else 0.0
            except ValueError as exc:
                raise ValueError(f"Parameter {name!r} has a non-numeric value.") from exc
        self.feature.parameters = parameters


class FeatureManagerDialog(QDialog):
    """Modal checkbox list of features with bulk select and delete.

    Mirrors the user's requested "See Background/Signal Features" popup:
    every feature gets a checkbox; Select all / Unselect all toggle the
    whole list and Delete selected closes the dialog, returning the chosen
    indices through :meth:`selected_indices`.
    """

    def __init__(self, title: str, entries: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(460, 380)
        self._deleted = False

        layout = QVBoxLayout(self)
        hint = QLabel("Tick features to delete, then press Delete selected.", self)
        hint.setObjectName("subtleBody")
        layout.addWidget(hint)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        container = QWidget(scroll)
        self._checkbox_layout = QVBoxLayout(container)
        self._checkbox_layout.setSpacing(4)
        self._checkboxes: list[QCheckBox] = []
        if entries:
            for entry in entries:
                checkbox = QCheckBox(entry, container)
                self._checkboxes.append(checkbox)
                self._checkbox_layout.addWidget(checkbox)
        else:
            empty = QLabel("No features yet.", container)
            empty.setObjectName("subtleBody")
            self._checkbox_layout.addWidget(empty)
        self._checkbox_layout.addStretch(1)
        scroll.setWidget(container)
        layout.addWidget(scroll, 1)

        select_row = QHBoxLayout()
        select_all = QPushButton("Select all", self)
        select_all.clicked.connect(lambda: self._set_all(True))
        unselect_all = QPushButton("Unselect all", self)
        unselect_all.clicked.connect(lambda: self._set_all(False))
        select_row.addWidget(select_all)
        select_row.addWidget(unselect_all)
        select_row.addStretch(1)
        layout.addLayout(select_row)

        action_row = QHBoxLayout()
        action_row.addStretch(1)
        close_button = QPushButton("Close", self)
        close_button.clicked.connect(self.reject)
        delete_button = QPushButton("Delete selected", self)
        delete_button.clicked.connect(self._delete_selected)
        action_row.addWidget(close_button)
        action_row.addWidget(delete_button)
        layout.addLayout(action_row)

    def _set_all(self, checked: bool) -> None:
        for checkbox in self._checkboxes:
            checkbox.setChecked(checked)

    def _delete_selected(self) -> None:
        self._deleted = True
        self.accept()

    def selected_indices(self) -> list[int]:
        """Return indices of ticked features, or an empty list if closed."""
        if not self._deleted:
            return []
        return [i for i, checkbox in enumerate(self._checkboxes) if checkbox.isChecked()]


class BackgroundLabWindow(QMainWindow):
    """Main window of the Background Lab mini-app."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Background Lab")
        self.resize(1500, 950)
        self.setMinimumSize(1150, 760)
        self.setStyleSheet(SYNTHWAVE_STYLESHEET + _EXTRA_STYLESHEET)

        # Background feature rows: each entry maps a feature instance to its
        # row widget and the index of the piecewise region it belongs to.
        self._bg_rows: list[dict] = []
        self._peak_rows: list[dict] = []
        self._cutoff_spins: list[QDoubleSpinBox] = []
        self._last_curves: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        backdrop = SynthwaveBackdrop(self)
        self.setCentralWidget(backdrop)

        outer = QHBoxLayout(backdrop)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        # ---- Left: control column inside a scrollable card ----
        controls_card = self._make_card(backdrop)
        controls_card.setFixedWidth(520)
        controls_layout = QVBoxLayout(controls_card)
        controls_layout.setContentsMargins(14, 14, 14, 14)
        controls_layout.setSpacing(10)

        scroll = QScrollArea(controls_card)
        scroll.setWidgetResizable(True)
        controls_body = QWidget(scroll)
        self._controls_layout = QVBoxLayout(controls_body)
        self._controls_layout.setSpacing(10)
        self._controls_layout.addWidget(self._build_xrange_card())
        self._controls_layout.addWidget(self._build_background_card())
        self._controls_layout.addWidget(self._build_signal_card())
        self._controls_layout.addWidget(self._build_export_card())
        self._controls_layout.addStretch(1)
        scroll.setWidget(controls_body)
        controls_layout.addWidget(scroll, 1)

        self.update_button = QPushButton("Update Plots", controls_card)
        self.update_button.clicked.connect(self._on_update)
        controls_layout.addWidget(self.update_button)

        self.status_label = QLabel("Add features, then press Update Plots.", controls_card)
        self.status_label.setObjectName("subtleBody")
        self.status_label.setWordWrap(True)
        controls_layout.addWidget(self.status_label)

        # ---- Right: the two plot cards ----
        plots_column = QVBoxLayout()
        plots_column.setSpacing(12)

        overlay_card = self._make_card(backdrop)
        overlay_layout = QVBoxLayout(overlay_card)
        overlay_title = QLabel("Components — signal (left axis) vs background (right axis)", overlay_card)
        overlay_title.setObjectName("sectionTitle")
        overlay_layout.addWidget(overlay_title)
        self.overlay_figure = Figure(figsize=(6, 4), facecolor=_AXES_FACE)
        self.overlay_canvas = FigureCanvasQTAgg(self.overlay_figure)
        overlay_layout.addWidget(self.overlay_canvas)
        plots_column.addWidget(overlay_card, 1)

        sum_card = self._make_card(backdrop)
        sum_layout = QVBoxLayout(sum_card)
        sum_title = QLabel("Total curve — background + signal", sum_card)
        sum_title.setObjectName("sectionTitle")
        sum_layout.addWidget(sum_title)
        self.sum_figure = Figure(figsize=(6, 3), facecolor=_AXES_FACE)
        self.sum_canvas = FigureCanvasQTAgg(self.sum_figure)
        sum_layout.addWidget(self.sum_canvas)
        plots_column.addWidget(sum_card, 1)

        outer.addWidget(controls_card)
        outer.addLayout(plots_column, 1)

    def _make_card(self, parent: QWidget) -> QFrame:
        card = QFrame(parent)
        card.setObjectName("card")
        return card

    def _build_xrange_card(self) -> QFrame:
        card = self._make_card(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        title = QLabel("X axis", card)
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        form = QFormLayout()
        form.setSpacing(6)
        self.x_min_spin = _make_double_spin(-0.5, decimals=4, step=0.05)
        self.x_max_spin = _make_double_spin(0.5, decimals=4, step=0.05)
        self.grid_mode_combo = QComboBox(card)
        self.grid_mode_combo.addItem("Number of points")
        self.grid_mode_combo.addItem("Sample spacing")
        self.grid_mode_combo.currentIndexChanged.connect(self._on_grid_mode_changed)
        self.n_points_spin = QSpinBox(card)
        self.n_points_spin.setRange(2, 1_000_000)
        self.n_points_spin.setValue(2000)
        # Spacing between adjacent x samples; emulates finite instrument
        # sampling speed and is common to background and signal since both
        # share the same x grid.
        self.spacing_spin = _make_double_spin(0.0005, minimum=1e-9, decimals=8, step=0.0001)
        # Live two-way sync: the read-only box always reflects the driving one.
        self.n_points_spin.valueChanged.connect(self._refresh_grid_derived)
        self.spacing_spin.valueChanged.connect(self._refresh_grid_derived)
        self.x_min_spin.valueChanged.connect(self._refresh_grid_derived)
        self.x_max_spin.valueChanged.connect(self._refresh_grid_derived)
        form.addRow(QLabel("x min", card), self.x_min_spin)
        form.addRow(QLabel("x max", card), self.x_max_spin)
        form.addRow(QLabel("grid by", card), self.grid_mode_combo)
        form.addRow(QLabel("points", card), self.n_points_spin)
        form.addRow(QLabel("sample spacing", card), self.spacing_spin)
        layout.addLayout(form)
        self._on_grid_mode_changed()
        return card

    def _on_grid_mode_changed(self) -> None:
        """Enable exactly one grid control based on the selected mode."""
        spacing_mode = self.grid_mode_combo.currentIndex() == 1
        self.spacing_spin.setEnabled(spacing_mode)
        self.n_points_spin.setEnabled(not spacing_mode)
        if spacing_mode:
            # Seed the spacing from the current points-based grid.
            span = self.x_max_spin.value() - self.x_min_spin.value()
            if span > 0:
                self.spacing_spin.setValue(span / max(2, self.n_points_spin.value()))
        self._refresh_grid_derived()

    def _refresh_grid_derived(self) -> None:
        """Update whichever grid box is read-only from the driving value.

        Points mode: the spacing box shows ``span / n_points`` so the
        requested point count fits inside ``[x_min, x_max]``.  Spacing
        mode: the points box shows how many samples of the given spacing
        fit, always including ``x_min`` and never exceeding ``x_max``.
        """
        span = self.x_max_spin.value() - self.x_min_spin.value()
        if span <= 0:
            return
        if self.grid_mode_combo.currentIndex() == 1:
            spacing = self.spacing_spin.value()
            # The spin's 1e-9 minimum rounds to 0 at 8 display decimals,
            # so a zero can reach here despite the declared minimum.
            if spacing <= 0:
                return
            count = max(2, int(np.floor(span / spacing)) + 1)
            self.n_points_spin.blockSignals(True)
            self.n_points_spin.setValue(count)
            self.n_points_spin.blockSignals(False)
        else:
            spacing = span / max(2, self.n_points_spin.value())
            self.spacing_spin.blockSignals(True)
            self.spacing_spin.setValue(spacing)
            self.spacing_spin.blockSignals(False)

    def _build_background_card(self) -> QFrame:
        card = self._make_card(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Background curve", card)
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        self.piecewise_check = QCheckBox("Piecewise background", card)
        self.piecewise_check.toggled.connect(self._on_piecewise_toggled)
        layout.addWidget(self.piecewise_check)

        regions_row = QHBoxLayout()
        self.region_count_label = QLabel("Regions", card)
        regions_row.addWidget(self.region_count_label)
        self.region_count_spin = QSpinBox(card)
        self.region_count_spin.setRange(2, 10)
        self.region_count_spin.setValue(2)
        self.region_count_spin.valueChanged.connect(self._rebuild_cutoff_spins)
        regions_row.addWidget(self.region_count_spin)
        regions_row.addStretch(1)
        layout.addLayout(regions_row)

        self._cutoffs_container = QWidget(card)
        self._cutoffs_layout = QVBoxLayout(self._cutoffs_container)
        self._cutoffs_layout.setContentsMargins(0, 0, 0, 0)
        self._cutoffs_layout.setSpacing(4)
        layout.addWidget(self._cutoffs_container)

        target_row = QHBoxLayout()
        self.region_target_label = QLabel("Add features to", card)
        target_row.addWidget(self.region_target_label)
        self.region_target_combo = QComboBox(card)
        target_row.addWidget(self.region_target_combo, 1)
        layout.addLayout(target_row)
        self._refresh_region_target_combo()

        ymax_row = QHBoxLayout()
        ymax_row.addWidget(QLabel("Background max (adjusted)", card))
        self.y_max_spin = _make_double_spin(1.0, minimum=1e-12, decimals=6, step=0.1)
        ymax_row.addWidget(self.y_max_spin, 1)
        layout.addLayout(ymax_row)

        self.noise_check = QCheckBox("Add Gaussian noise", card)
        layout.addWidget(self.noise_check)
        noise_row = QHBoxLayout()
        noise_row.addWidget(QLabel("sigma", card))
        self.noise_sigma_spin = _make_double_spin(0.01, minimum=0.0, decimals=6, step=0.005)
        noise_row.addWidget(self.noise_sigma_spin, 1)
        noise_row.addWidget(QLabel("seed", card))
        self.noise_seed_spin = QSpinBox(card)
        self.noise_seed_spin.setRange(0, 2_147_483_647)
        self.noise_seed_spin.setValue(42)
        noise_row.addWidget(self.noise_seed_spin)
        layout.addLayout(noise_row)

        buttons_row = QHBoxLayout()
        add_button = QPushButton("Add Feature", card)
        menu = QMenu(add_button)
        for label, factory in BACKGROUND_FEATURE_MENU:
            action = menu.addAction(label)
            action.triggered.connect(
                lambda _checked=False, f=factory: self._add_background_feature(f())
            )
        add_button.setMenu(menu)
        buttons_row.addWidget(add_button)

        manage_button = QPushButton("See Background Features", card)
        manage_button.clicked.connect(self._manage_background_features)
        buttons_row.addWidget(manage_button)
        layout.addLayout(buttons_row)

        self._bg_features_container = QWidget(card)
        self._bg_features_layout = QVBoxLayout(self._bg_features_container)
        self._bg_features_layout.setContentsMargins(0, 0, 0, 0)
        self._bg_features_layout.setSpacing(8)
        layout.addWidget(self._bg_features_container)

        self._on_piecewise_toggled(False)
        return card

    def _build_signal_card(self) -> QFrame:
        card = self._make_card(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Signal curve (peaks)", card)
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        buttons_row = QHBoxLayout()
        add_button = QPushButton("Add Peak", card)
        menu = QMenu(add_button)
        for label, factory in SIGNAL_FEATURE_MENU:
            action = menu.addAction(label)
            action.triggered.connect(
                lambda _checked=False, f=factory: self._add_signal_feature(f())
            )
        add_button.setMenu(menu)
        buttons_row.addWidget(add_button)

        manage_button = QPushButton("See Signal Features", card)
        manage_button.clicked.connect(self._manage_signal_features)
        buttons_row.addWidget(manage_button)
        layout.addLayout(buttons_row)

        self._peak_features_container = QWidget(card)
        self._peak_features_layout = QVBoxLayout(self._peak_features_container)
        self._peak_features_layout.setContentsMargins(0, 0, 0, 0)
        self._peak_features_layout.setSpacing(8)
        layout.addWidget(self._peak_features_container)
        return card

    def _build_export_card(self) -> QFrame:
        card = self._make_card(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Export", card)
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        csv_button = QPushButton("Save Curves as CSV…", card)
        csv_button.clicked.connect(self._export_csv)
        layout.addWidget(csv_button)

        peaks_button = QPushButton("Save Peak Summary…", card)
        peaks_button.clicked.connect(self._save_peak_summary)
        layout.addWidget(peaks_button)

        recipe_row = QHBoxLayout()
        save_recipe = QPushButton("Save Recipe…", card)
        save_recipe.clicked.connect(self._save_recipe)
        load_recipe = QPushButton("Load Recipe…", card)
        load_recipe.clicked.connect(self._load_recipe)
        recipe_row.addWidget(save_recipe)
        recipe_row.addWidget(load_recipe)
        layout.addLayout(recipe_row)
        return card

    # ------------------------------------------------------------------
    # Piecewise region management
    # ------------------------------------------------------------------

    def _on_piecewise_toggled(self, checked: bool) -> None:
        # Region controls only exist in piecewise mode, so hide them
        # entirely rather than merely disabling them.
        self.region_count_label.setVisible(checked)
        self.region_count_spin.setVisible(checked)
        self._cutoffs_container.setVisible(checked)
        self.region_target_label.setVisible(checked)
        self.region_target_combo.setVisible(checked)
        if checked:
            self._rebuild_cutoff_spins()
        self._refresh_region_target_combo()
        self._rebuild_background_rows()

    def _rebuild_cutoff_spins(self) -> None:
        """Recreate the internal-boundary editors for the region count.

        Existing values are kept where possible; new boundaries default to
        evenly spaced positions across the current x range.
        """
        old_values = [spin.value() for spin in self._cutoff_spins]
        while self._cutoffs_layout.count():
            item = self._cutoffs_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cutoff_spins = []

        count = self.region_count_spin.value()
        x_min, x_max = self.x_min_spin.value(), self.x_max_spin.value()
        for index in range(count - 1):
            default = (
                old_values[index]
                if index < len(old_values)
                else x_min + (x_max - x_min) * (index + 1) / count
            )
            row = QHBoxLayout()
            row.addWidget(QLabel(f"Boundary {index + 1} (end of region {index + 1})", self))
            spin = _make_double_spin(default, decimals=4, step=0.05)
            row.addWidget(spin, 1)
            container = QWidget(self)
            container.setLayout(row)
            self._cutoffs_layout.addWidget(container)
            self._cutoff_spins.append(spin)

        self._refresh_region_target_combo()
        self._rebuild_background_rows()

    def _refresh_region_target_combo(self) -> None:
        self.region_target_combo.clear()
        count = self.region_count_spin.value() if self.piecewise_check.isChecked() else 1
        for index in range(count):
            self.region_target_combo.addItem(f"Region {index + 1}")

    def _region_boundaries(self) -> list[tuple[float, float]]:
        """Return (start, end) pairs for all regions from current controls.

        Cutoffs are sorted and clamped into the open x range so malformed
        input cannot crash evaluation — it is the user's job to pick
        sensible boundaries, but the app should not fall over on them.
        """
        x_min, x_max = self.x_min_spin.value(), self.x_max_spin.value()
        if not self.piecewise_check.isChecked():
            return [(x_min, x_max)]
        cutoffs = sorted(
            min(max(spin.value(), x_min), x_max) for spin in self._cutoff_spins
        )
        edges = [x_min, *cutoffs, x_max]
        return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    # ------------------------------------------------------------------
    # Feature add / remove
    # ------------------------------------------------------------------

    def _make_feature_row(self, feature: Feature) -> QWidget:
        """Create the right row widget for a feature instance."""
        if isinstance(feature, PolynomialFeature):
            return PolynomialFeatureRow(feature)
        if isinstance(feature, CustomExpressionFeature):
            return CustomExpressionRow(feature)
        if isinstance(feature, SinusoidFeature):
            row = SinusoidFeatureRow(feature)
            row.periods_changed.connect(self._refresh_period_hints)
            return row
        return FeatureRow(feature)

    def _add_background_feature(self, feature: Feature) -> None:
        region_index = (
            self.region_target_combo.currentIndex() if self.piecewise_check.isChecked() else 0
        )
        region_index = max(0, region_index)
        self._bg_rows.append({"feature": feature, "region": region_index, "row": None})
        self._rebuild_background_rows()
        self.status_label.setText(
            f"Added {feature.display_name} to region {region_index + 1}. Press Update Plots to redraw."
        )

    def _add_signal_feature(self, feature: Feature) -> None:
        self._peak_rows.append({"feature": feature, "row": None})
        self._rebuild_signal_rows()
        self.status_label.setText(
            f"Added {feature.display_name}. Press Update Plots to redraw."
        )

    def _rebuild_background_rows(self) -> None:
        """Re-render background feature rows grouped by region."""
        while self._bg_features_layout.count():
            item = self._bg_features_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        boundaries = self._region_boundaries()
        # Clamp stale region indices if the region count shrank.
        for row in self._bg_rows:
            row["region"] = min(row["region"], len(boundaries) - 1)
            row["row"] = None

        piecewise = self.piecewise_check.isChecked()
        for region_index, (start, end) in enumerate(boundaries):
            region_rows = [r for r in self._bg_rows if r["region"] == region_index]
            if piecewise:
                header = QLabel(
                    f"Region {region_index + 1}: [{start:.4f}, {end:.4f}]",
                    self._bg_features_container,
                )
                header.setObjectName("subtleBody")
                self._bg_features_layout.addWidget(header)
            for row in region_rows:
                row_widget = self._make_feature_row(row["feature"])
                row["row"] = row_widget
                self._bg_features_layout.addWidget(row_widget)

    def _rebuild_signal_rows(self) -> None:
        while self._peak_features_layout.count():
            item = self._peak_features_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for row in self._peak_rows:
            row_widget = self._make_feature_row(row["feature"])
            row["row"] = row_widget
            self._peak_features_layout.addWidget(row_widget)

    def _manage_background_features(self) -> None:
        ordered = sorted(self._bg_rows, key=lambda r: r["region"])
        entries = [
            f"Region {row['region'] + 1} — {row['feature'].summary()}" for row in ordered
        ]
        dialog = FeatureManagerDialog("Background Features", entries, self)
        dialog.exec()
        to_delete = set(dialog.selected_indices())
        if not to_delete:
            return
        self._bg_rows = [row for i, row in enumerate(ordered) if i not in to_delete]
        self._rebuild_background_rows()
        self.status_label.setText(f"Deleted {len(to_delete)} background feature(s). Press Update Plots.")

    def _manage_signal_features(self) -> None:
        entries = [row["feature"].summary() for row in self._peak_rows]
        dialog = FeatureManagerDialog("Signal Features", entries, self)
        dialog.exec()
        to_delete = set(dialog.selected_indices())
        if not to_delete:
            return
        self._peak_rows = [row for i, row in enumerate(self._peak_rows) if i not in to_delete]
        self._rebuild_signal_rows()
        self.status_label.setText(f"Deleted {len(to_delete)} signal peak(s). Press Update Plots.")

    # ------------------------------------------------------------------
    # Evaluation and plotting
    # ------------------------------------------------------------------

    def _collect_recipe(self) -> CurveRecipe:
        """Snapshot the current UI state into a :class:`CurveRecipe`."""
        for row in self._bg_rows:
            if row["row"] is not None:
                row["row"].sync_to_feature()
        for row in self._peak_rows:
            if row["row"] is not None:
                row["row"].sync_to_feature()

        boundaries = self._region_boundaries()
        regions = [
            BackgroundRegion(
                start=start,
                end=end,
                features=[r["feature"] for r in self._bg_rows if r["region"] == i],
            )
            for i, (start, end) in enumerate(boundaries)
        ]
        spacing_mode = self.grid_mode_combo.currentIndex() == 1
        return CurveRecipe(
            x_min=self.x_min_spin.value(),
            x_max=self.x_max_spin.value(),
            n_points=self.n_points_spin.value(),
            sample_spacing=self.spacing_spin.value() if spacing_mode else None,
            piecewise=self.piecewise_check.isChecked(),
            regions=regions,
            target_max=self.y_max_spin.value(),
            noise=NoiseConfig(
                enabled=self.noise_check.isChecked(),
                sigma=self.noise_sigma_spin.value(),
                seed=self.noise_seed_spin.value(),
            ),
            peaks=[row["feature"] for row in self._peak_rows],
        )

    def _on_update(self) -> None:
        """Re-evaluate both curves from the UI state and redraw both plots."""
        try:
            recipe = self._collect_recipe()
            if recipe.x_max <= recipe.x_min:
                raise ValueError("x max must be greater than x min.")
            x = recipe.x_grid()
            background = recipe.background()
            signal = recipe.signal()
            total = background + signal
        except Exception as exc:  # noqa: BLE001 - surface any model error to the user.
            self.status_label.setText(f"Update failed: {exc}")
            return

        self._last_curves = (x, background, signal, total)
        components = evaluate_background_components(x, recipe.regions, recipe.target_max)
        self._redraw_plots(x, background, signal, total, components)
        self._refresh_period_hints()
        self.status_label.setText(
            f"Updated: {sum(len(r.features) for r in recipe.regions)} background feature(s), "
            f"{len(recipe.peaks)} peak(s)."
        )

    def _refresh_period_hints(self) -> None:
        """Refresh sinusoid 'periods across range' labels."""
        boundaries = self._region_boundaries()
        for row in self._bg_rows:
            row_widget = row.get("row")
            if isinstance(row_widget, SinusoidFeatureRow):
                start, end = boundaries[row["region"]]
                row_widget.refresh_periods(end - start)

    @staticmethod
    def _style_axes(ax) -> None:
        ax.set_facecolor(_AXES_FACE)
        ax.tick_params(colors=_TEXT_COLOR)
        ax.xaxis.label.set_color(_TEXT_COLOR)
        ax.yaxis.label.set_color(_TEXT_COLOR)
        ax.title.set_color(_TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_color("#3a2d5c")
        ax.grid(True, alpha=0.25, color=_GRID_COLOR)

    def _redraw_plots(
        self,
        x: np.ndarray,
        background: np.ndarray,
        signal: np.ndarray,
        total: np.ndarray,
        components: list[dict] | None = None,
    ) -> None:
        # Overlay: signal on the left y-axis, background on the right.
        self.overlay_figure.clear()
        ax_signal = self.overlay_figure.add_subplot(111)
        ax_background = ax_signal.twinx()

        # Individual background features, faded so the total stays dominant.
        # They share the background's right-hand y-axis and its scaling, so
        # the components visually sum to the total background curve.
        if components:
            cmap = colormaps["Pastel2"]
            count = max(len(components), 1)
            for index, component in enumerate(components):
                ax_background.plot(
                    x,
                    np.asarray(component["curve"], dtype=float),
                    color=cmap(index / count),
                    lw=1.2,
                    alpha=0.5,
                    zorder=2,
                )

        line_signal, = ax_signal.plot(x, signal, color=_SIGNAL_COLOR, lw=2.0, label="Signal")
        line_background, = ax_background.plot(
            x, background, color=_BACKGROUND_COLOR, lw=2.0, label="Background"
        )
        self._style_axes(ax_signal)
        ax_background.tick_params(colors=_TEXT_COLOR)
        for spine in ax_background.spines.values():
            spine.set_color("#3a2d5c")
        ax_signal.set_xlabel("x")
        ax_signal.set_ylabel("Signal", color=_SIGNAL_COLOR)
        ax_background.set_ylabel("Background", color=_BACKGROUND_COLOR)
        ax_signal.legend(
            handles=[line_signal, line_background],
            loc="best",
            facecolor=_AXES_FACE,
            labelcolor=_TEXT_COLOR,
        )
        self.overlay_figure.tight_layout()
        self.overlay_canvas.draw_idle()

        # Sum plot.
        self.sum_figure.clear()
        ax_total = self.sum_figure.add_subplot(111)
        ax_total.plot(x, total, color=_TOTAL_COLOR, lw=2.2, label="Background + Signal")
        self._style_axes(ax_total)
        ax_total.set_xlabel("x")
        ax_total.set_ylabel("Total current")
        ax_total.legend(loc="best", facecolor=_AXES_FACE, labelcolor=_TEXT_COLOR)
        self.sum_figure.tight_layout()
        self.sum_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _export_csv(self) -> None:
        if self._last_curves is None:
            self._on_update()
            if self._last_curves is None:
                return
        path_text, _ = QFileDialog.getSaveFileName(
            self, "Save curves as CSV", "background_lab_curve.csv", "CSV files (*.csv)"
        )
        if not path_text:
            return
        x, background, signal, total = self._last_curves
        pd.DataFrame(
            {"x": x, "background": background, "signal": signal, "total": total}
        ).to_csv(path_text, index=False)
        self.status_label.setText(f"Saved curves to {path_text}")

    def _save_peak_summary(self) -> None:
        """Write the per-feature attribute summary (peaks + background) as JSON."""
        recipe = self._collect_recipe()
        if not recipe.peaks and not any(r.features for r in recipe.regions):
            self.status_label.setText("No peaks or background features to summarize.")
            return
        path_text, _ = QFileDialog.getSaveFileName(
            self, "Save feature summary", "background_lab_summary.json", "JSON files (*.json)"
        )
        if not path_text:
            return
        payload = {
            "version": 2,
            "peak_count": len(recipe.peaks),
            "peaks": peak_summary(recipe.peaks),
            "background_feature_count": sum(len(r.features) for r in recipe.regions),
            "background_features": background_summary(recipe.regions),
        }
        Path(path_text).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.status_label.setText(f"Saved feature summary to {path_text}")

    def _save_recipe(self) -> None:
        path_text, _ = QFileDialog.getSaveFileName(
            self, "Save recipe", "background_lab_recipe.json", "JSON files (*.json)"
        )
        if not path_text:
            return
        self._collect_recipe().save(Path(path_text))
        self.status_label.setText(f"Saved recipe to {path_text}")

    def _load_recipe(self) -> None:
        path_text, _ = QFileDialog.getOpenFileName(
            self, "Load recipe", "", "JSON files (*.json)"
        )
        if not path_text:
            return
        try:
            recipe = CurveRecipe.load(Path(path_text))
        except Exception as exc:  # noqa: BLE001 - report malformed files to the user.
            self.status_label.setText(f"Could not load recipe: {exc}")
            return
        self._apply_recipe(recipe)
        self.status_label.setText(f"Loaded recipe from {path_text}. Press Update Plots to redraw.")

    def _apply_recipe(self, recipe: CurveRecipe) -> None:
        """Push a loaded recipe into all UI controls and feature rows."""
        self.x_min_spin.setValue(recipe.x_min)
        self.x_max_spin.setValue(recipe.x_max)
        self.n_points_spin.setValue(recipe.n_points)
        if recipe.sample_spacing is not None and recipe.sample_spacing > 0:
            self.grid_mode_combo.setCurrentIndex(1)
            self.spacing_spin.setValue(recipe.sample_spacing)
        else:
            self.grid_mode_combo.setCurrentIndex(0)
        self.y_max_spin.setValue(max(recipe.target_max or 1.0, 1e-12))
        self.noise_check.setChecked(recipe.noise.enabled)
        self.noise_sigma_spin.setValue(recipe.noise.sigma)
        self.noise_seed_spin.setValue(recipe.noise.seed)

        self.piecewise_check.setChecked(recipe.piecewise)
        if recipe.piecewise and len(recipe.regions) >= 2:
            self.region_count_spin.setValue(len(recipe.regions))
            # Region end values (except the last) become the boundary spins.
            for index, spin in enumerate(self._cutoff_spins):
                if index < len(recipe.regions) - 1:
                    spin.setValue(recipe.regions[index].end)

        self._bg_rows = []
        for region_index, region in enumerate(recipe.regions):
            for feature in region.features:
                self._bg_rows.append(
                    {"feature": feature, "region": region_index if recipe.piecewise else 0, "row": None}
                )
        self._peak_rows = [{"feature": peak, "row": None} for peak in recipe.peaks]
        self._rebuild_background_rows()
        self._rebuild_signal_rows()


def main() -> None:
    """Launch the Background Lab window as a standalone application."""
    application = QApplication.instance()
    owns_application = application is None
    if application is None:
        application = QApplication(sys.argv)
        application.setApplicationName("Background Lab")

    window = BackgroundLabWindow()
    window.show()
    if owns_application:
        application.exec()


if __name__ == "__main__":
    main()

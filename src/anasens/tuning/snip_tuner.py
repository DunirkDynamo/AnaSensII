"""Lightweight SNIP tuning workflow for a single curve.

This module is intentionally small and file-oriented: it loads one curve,
applies the pipeline's cut helper (and optional Savitzky-Golay smoothing,
off by default), sweeps candidate SNIP parameters, and optionally runs one
moving-average baseline comparison so the SNIP candidates can be judged
against a non-SNIP reference.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import peak_widths
from tkinter import Tk, StringVar, Toplevel, messagebox, ttk

from anasens.features.integration import integrate_simpson
from anasens.features.peaks import find_peaks_with_widths
from anasens.preprocess.baseline import baseline_subtraction
from anasens.preprocess.cutoff import cut_points
from anasens.preprocess.smoothing import smooth_voltammogram


def run_baseline_tuning(
    input_file: Path,
    output_dir: Path,
    baseline_method: str = "snip",
    baseline_parameter_values: list[int] | None = None,
    compare_moving_average: bool = False,
    moving_average_window_size: int | None = None,
    moving_average_max_iter: int | None = None,
    moving_average_forward: bool | None = None,
    truth_csv: Path | None = None,
    settings_json: Path | None = None,
    x_column: str | None = None,
    y_column: str | None = None,
    cut_start_points: int | None = None,
    cut_end_points: int | None = None,
    smooth_window_length: int | None = None,
    smooth_polyorder: int | None = None,
    smooth_enabled: bool = False,
) -> pd.DataFrame:
    """Tune baseline parameters for one curve and persist outputs.

    Args:
        input_file: Curve file to analyze. CSV and Excel are supported.
        output_dir: Root folder for the tuning outputs.
        baseline_method: Baseline algorithm to tune. Supported values are
            ``"snip"`` and ``"rolling_ball"``.
        baseline_parameter_values: Candidate parameter values for the
            selected method. For SNIP, values are expected FWHM. For
            rolling_ball,
            values are half-window sizes where ``0`` means auto.
        compare_moving_average: If True, run one moving-average baseline
            comparison using the smoothed trace.
        moving_average_window_size: Override for the comparison baseline's
            moving-average window size.
        moving_average_max_iter: Override for the comparison baseline's
            iteration cap.
        moving_average_forward: Override for the comparison baseline's
            sweep direction.  None keeps the settings-JSON value.
        truth_csv: Optional Background Lab CSV export (columns
            ``x, background, signal, total``) providing ground-truth curves
            for the overlay plots.
        settings_json: Optional preprocessing defaults JSON.
        x_column: Optional x-axis column name override.
        y_column: Optional y-axis column name override.
        cut_start_points: Optional override for leading-point cut.
        cut_end_points: Optional override for trailing-point cut.
        smooth_window_length: Optional override for Savitzky-Golay window.
        smooth_polyorder: Optional override for Savitzky-Golay polyorder.
        smooth_enabled: Whether to Savitzky-Golay-smooth the trace before
            SNIP.  Off by default: the tuner analyzes the raw (cut,
            sign-normalised) curve unless this is enabled.

    Returns:
        DataFrame with one row per parameter pair and selected peak summary.
    """
    frame = _load_curve_frame(input_file)
    x_name, y_name = _resolve_curve_columns(frame, x_column, y_column)

    defaults = _load_settings_defaults(settings_json)
    method = str(baseline_method).strip().lower()
    if method not in {"snip", "rolling_ball"}:
        raise ValueError(f"Unsupported baseline_method: {baseline_method!r}")

    default_parameter_values = [
        defaults["baseline_expected_fwhm"] if method == "snip" else defaults["rolling_ball_half_window"]
    ]
    cut_start = defaults["cut_start_points"] if cut_start_points is None else max(0, int(cut_start_points))
    cut_end = defaults["cut_end_points"] if cut_end_points is None else max(0, int(cut_end_points))
    smooth_window = (
        defaults["smooth_window_length"]
        if smooth_window_length is None
        else max(3, int(smooth_window_length))
    )
    smooth_poly = defaults["smooth_polyorder"] if smooth_polyorder is None else max(1, int(smooth_polyorder))

    x_values = pd.to_numeric(frame[x_name], errors="coerce")
    y_values = pd.to_numeric(frame[y_name], errors="coerce")
    analysis_frame = pd.DataFrame({x_name: x_values, y_name: y_values}).dropna(subset=[x_name, y_name])
    if analysis_frame.empty:
        raise ValueError("Selected curve columns do not contain numeric data.")

    analysis_frame = cut_points(analysis_frame, cut_start=cut_start, cut_end=cut_end)
    if analysis_frame.empty:
        raise ValueError("Cut settings removed all data from the curve.")

    x = analysis_frame[x_name].to_numpy(dtype=float)
    original = analysis_frame[y_name].to_numpy(dtype=float)
    # Keep the raw curve for export, but normalize the working signal if the
    # net current is negative so the tuning path matches the main pipeline.
    processing_current = original.copy()
    if float(processing_current.sum()) < 0:
        processing_current = -processing_current

    # Smoothing is opt-in for this tuner: SNIP runs on the raw (cut,
    # sign-normalised) trace unless the user explicitly enables it.
    smoothed = (
        smooth_voltammogram(
            processing_current,
            window_length=smooth_window,
            polyorder=smooth_poly,
        )
        if smooth_enabled
        else processing_current
    )

    tuning_root = output_dir / input_file.stem
    tuning_root.mkdir(parents=True, exist_ok=True)

    # Optional ground truth from Background Lab: interpolated onto the
    # post-cut x grid and sign-flipped when the tuner flipped the working
    # signal.  When smoothing is enabled, the truth components are smoothed
    # with the same Savitzky-Golay settings for a like-for-like comparison
    # (SG is linear, so smoothing the components equals smoothing their
    # sum); when smoothing is off, the raw truth is already the fair target.
    truth_curves: dict[str, np.ndarray] | None = None
    if truth_csv is not None:
        truth_curves = _load_truth_curves(truth_csv, x, flip=bool(float(original.sum()) < 0))
        if smooth_enabled:
            truth_curves = {
                name: smooth_voltammogram(values, window_length=smooth_window, polyorder=smooth_poly)
                for name, values in truth_curves.items()
            }
    truth_suffix = " (smoothed)" if smooth_enabled else ""
    truth_signal_curve = (
        (f"True signal{truth_suffix}", truth_curves["signal"], "#22d3ee") if truth_curves is not None else None
    )
    truth_background_curve = (
        (f"True background{truth_suffix}", truth_curves["background"], "#ff5ac8") if truth_curves is not None else None
    )

    moving_average_defaults = _load_moving_average_defaults(settings_json)
    comparison_overlay_curve: dict[str, Any] | None = None
    comparison_baseline_curve: dict[str, Any] | None = None
    if compare_moving_average:
        comparison_window = (
            moving_average_defaults["window_size"]
            if moving_average_window_size is None
            else max(1, int(moving_average_window_size))
        )
        comparison_max_iter = (
            moving_average_defaults["max_iter"]
            if moving_average_max_iter is None
            else max(1, int(moving_average_max_iter))
        )
        comparison_forward = (
            bool(moving_average_defaults["forward"])
            if moving_average_forward is None
            else bool(moving_average_forward)
        )
        comparison_corrected, comparison_baseline = baseline_subtraction(
            x,
            smoothed,
            algo="moving_average",
            moving_average_window_size=comparison_window,
            moving_average_forward=comparison_forward,
            moving_average_max_iter=comparison_max_iter,
        )
        comparison_label = (
            f"Moving average (window={comparison_window}, iter={comparison_max_iter})"
            if comparison_forward
            else f"Moving average backward (window={comparison_window}, iter={comparison_max_iter})"
        )
        comparison_overlay_curve = {"label": comparison_label, "curve": comparison_corrected}
        comparison_baseline_curve = {"label": comparison_label, "curve": comparison_baseline}

        comparison_dir = tuning_root / "moving_average_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        _write_curve_csv(comparison_dir / "original_curve.csv", x_name, x, "original", original)
        _write_curve_csv(comparison_dir / "baseline_curve.csv", x_name, x, "baseline", comparison_baseline)
        _write_curve_csv(comparison_dir / "peak_curve.csv", x_name, x, "peak", comparison_corrected)
        comparison_title = (
            f"Moving average comparison | window={comparison_window} | iter={comparison_max_iter}"
        )
        _save_overlay_plot(
            comparison_dir / "peak_baseline_overlay.png",
            x,
            comparison_baseline,
            comparison_corrected,
            x_name,
            "Current",
            comparison_title,
            "Baseline",
            "Peak (baseline-subtracted)",
            truth_curve=truth_signal_curve,
        )
        _save_overlay_plot(
            comparison_dir / "original_baseline_overlay.png",
            x,
            original,
            comparison_baseline,
            x_name,
            "Current",
            comparison_title,
            "Original curve",
            "Baseline",
            truth_curve=truth_background_curve,
        )

    parameter_values = baseline_parameter_values or default_parameter_values

    rows: list[dict[str, Any]] = []
    overlay_curves: list[dict[str, Any]] = []
    baseline_overlay_curves: list[dict[str, Any]] = []
    for parameter_value in parameter_values:
        parameter_value = int(parameter_value)
        if method == "snip":
            combo_name = f"fwhm_{parameter_value}"
        else:
            combo_name = "half_window_auto" if parameter_value <= 0 else f"half_window_{parameter_value}"
        combo_dir = tuning_root / combo_name
        combo_dir.mkdir(parents=True, exist_ok=True)

        if method == "snip":
            corrected, baseline = baseline_subtraction(
                x,
                smoothed,
                algo="snip",
                snip_expected_fwhm=parameter_value,
            )
            effective_snip_half_window = max(1, int(round(float(parameter_value) / 2.0)))
            parameter_columns: dict[str, Any] = {
                "baseline_expected_fwhm": parameter_value,
                "effective_snip_half_window": effective_snip_half_window,
            }
            overlay_label = f"FWHM={parameter_value}"
            title = (
                f"SNIP tuning | expected FWHM={parameter_value} "
                f"| effective half-window={effective_snip_half_window}"
            )
        else:
            corrected, baseline = baseline_subtraction(
                x,
                smoothed,
                algo="rolling_ball",
                rolling_ball_half_window=None if parameter_value <= 0 else parameter_value,
            )
            parameter_columns = {
                "rolling_ball_half_window": parameter_value,
            }
            overlay_label = (
                "Rolling-ball half_window=auto"
                if parameter_value <= 0
                else f"Rolling-ball half_window={parameter_value}"
            )
            title = (
                "Rolling-ball tuning | half-window=auto"
                if parameter_value <= 0
                else f"Rolling-ball tuning | half-window={parameter_value}"
            )

        peak_stats = _measure_dominant_peak(x, corrected, baseline)
        row = {
            "input_file": str(input_file),
            "curve_name": input_file.stem,
            "baseline_method": method,
            "x_column": x_name,
            "y_column": y_name,
            "cut_start_points": cut_start,
            "cut_end_points": cut_end,
            "smoothing_enabled": bool(smooth_enabled),
            "smooth_window_length": smooth_window if smooth_enabled else np.nan,
            "smooth_polyorder": smooth_poly if smooth_enabled else np.nan,
            **parameter_columns,
            **peak_stats,
            "original_curve_csv": str(combo_dir / "original_curve.csv"),
            "baseline_curve_csv": str(combo_dir / "baseline_curve.csv"),
            "peak_curve_csv": str(combo_dir / "peak_curve.csv"),
            "overlay_peak_baseline_png": str(combo_dir / "peak_baseline_overlay.png"),
            "overlay_original_baseline_png": str(combo_dir / "original_baseline_overlay.png"),
        }
        rows.append(row)
        overlay_curves.append({"label": overlay_label, "curve": corrected})
        baseline_overlay_curves.append({"label": overlay_label, "curve": baseline})

        _write_curve_csv(combo_dir / "original_curve.csv", x_name, x, "original", original)
        _write_curve_csv(combo_dir / "baseline_curve.csv", x_name, x, "baseline", baseline)
        _write_curve_csv(combo_dir / "peak_curve.csv", x_name, x, "peak", corrected)

        _save_overlay_plot(
            combo_dir / "peak_baseline_overlay.png",
            x,
            baseline,
            corrected,
            x_name,
            "Current",
            title,
            "Baseline",
            "Peak (baseline-subtracted)",
            truth_curve=truth_signal_curve,
        )
        _save_overlay_plot(
            combo_dir / "original_baseline_overlay.png",
            x,
            original,
            baseline,
            x_name,
            "Current",
            title,
            "Original curve",
            "Baseline",
            truth_curve=truth_background_curve,
            extra_curve=("Smoothed curve (SNIP input)", smoothed, "#8b5cf6") if smooth_enabled else None,
        )

    if comparison_overlay_curve is not None:
        overlay_curves.append(comparison_overlay_curve)
    if comparison_baseline_curve is not None:
        baseline_overlay_curves.append(comparison_baseline_curve)

    if overlay_curves:
        _save_multi_curve_plot(
            tuning_root / "all_parameter_combination_peak_overlays.png",
            x,
            overlay_curves,
            x_name,
            "Current",
            f"{method.upper()} tuning | extracted peak overlays across parameter combinations",
            truth_curve=truth_signal_curve,
        )

    if baseline_overlay_curves:
        _save_multi_curve_plot(
            tuning_root / "all_parameter_combination_baseline_overlays.png",
            x,
            baseline_overlay_curves,
            x_name,
            "Current",
            f"{method.upper()} tuning | baseline overlays across parameter combinations",
            reference_curve=("Original curve", original),
            truth_curve=truth_background_curve,
            # When smoothing is enabled, show the smoothed trace the SNIP
            # estimates were actually derived from.
            extra_curve=("Smoothed curve (SNIP input)", smoothed, "#8b5cf6") if smooth_enabled else None,
        )

    results = pd.DataFrame(rows)
    _coerce_numeric_result_columns(results)

    results_path = tuning_root / f"{method}_tuning_results.csv"
    results.to_csv(results_path, index=False)

    excel_path = tuning_root / f"{method}_tuning_results.xlsx"
    results.to_excel(excel_path, index=False)
    return results


def run_snip_tuning(
    input_file: Path,
    output_dir: Path,
    baseline_expected_fwhm_values: list[int] | None = None,
    compare_moving_average: bool = False,
    moving_average_window_size: int | None = None,
    moving_average_max_iter: int | None = None,
    moving_average_forward: bool | None = None,
    truth_csv: Path | None = None,
    settings_json: Path | None = None,
    x_column: str | None = None,
    y_column: str | None = None,
    cut_start_points: int | None = None,
    cut_end_points: int | None = None,
    smooth_window_length: int | None = None,
    smooth_polyorder: int | None = None,
    smooth_enabled: bool = False,
) -> pd.DataFrame:
    """Tune SNIP baseline parameters for one curve and persist outputs."""
    return run_baseline_tuning(
        input_file=input_file,
        output_dir=output_dir,
        baseline_method="snip",
        baseline_parameter_values=baseline_expected_fwhm_values,
        compare_moving_average=compare_moving_average,
        moving_average_window_size=moving_average_window_size,
        moving_average_max_iter=moving_average_max_iter,
        moving_average_forward=moving_average_forward,
        truth_csv=truth_csv,
        settings_json=settings_json,
        x_column=x_column,
        y_column=y_column,
        cut_start_points=cut_start_points,
        cut_end_points=cut_end_points,
        smooth_window_length=smooth_window_length,
        smooth_polyorder=smooth_polyorder,
        smooth_enabled=smooth_enabled,
    )


def run_rolling_ball_tuning(
    input_file: Path,
    output_dir: Path,
    rolling_ball_half_window_values: list[int] | None = None,
    compare_moving_average: bool = False,
    moving_average_window_size: int | None = None,
    moving_average_max_iter: int | None = None,
    moving_average_forward: bool | None = None,
    truth_csv: Path | None = None,
    settings_json: Path | None = None,
    x_column: str | None = None,
    y_column: str | None = None,
    cut_start_points: int | None = None,
    cut_end_points: int | None = None,
    smooth_window_length: int | None = None,
    smooth_polyorder: int | None = None,
    smooth_enabled: bool = False,
) -> pd.DataFrame:
    """Tune rolling-ball baseline parameters for one curve and persist outputs."""
    return run_baseline_tuning(
        input_file=input_file,
        output_dir=output_dir,
        baseline_method="rolling_ball",
        baseline_parameter_values=rolling_ball_half_window_values,
        compare_moving_average=compare_moving_average,
        moving_average_window_size=moving_average_window_size,
        moving_average_max_iter=moving_average_max_iter,
        moving_average_forward=moving_average_forward,
        truth_csv=truth_csv,
        settings_json=settings_json,
        x_column=x_column,
        y_column=y_column,
        cut_start_points=cut_start_points,
        cut_end_points=cut_end_points,
        smooth_window_length=smooth_window_length,
        smooth_polyorder=smooth_polyorder,
        smooth_enabled=smooth_enabled,
    )


def run_mor_tuning(
    input_file: Path,
    output_dir: Path,
    mor_half_window_values: list[int] | None = None,
    compare_moving_average: bool = False,
    moving_average_window_size: int | None = None,
    moving_average_max_iter: int | None = None,
    moving_average_forward: bool | None = None,
    truth_csv: Path | None = None,
    settings_json: Path | None = None,
    x_column: str | None = None,
    y_column: str | None = None,
    cut_start_points: int | None = None,
    cut_end_points: int | None = None,
    smooth_window_length: int | None = None,
    smooth_polyorder: int | None = None,
    smooth_enabled: bool = False,
) -> pd.DataFrame:
    """Compatibility alias: MOR tuning now maps to rolling-ball tuning."""
    return run_rolling_ball_tuning(
        input_file=input_file,
        output_dir=output_dir,
        rolling_ball_half_window_values=mor_half_window_values,
        compare_moving_average=compare_moving_average,
        moving_average_window_size=moving_average_window_size,
        moving_average_max_iter=moving_average_max_iter,
        moving_average_forward=moving_average_forward,
        truth_csv=truth_csv,
        settings_json=settings_json,
        x_column=x_column,
        y_column=y_column,
        cut_start_points=cut_start_points,
        cut_end_points=cut_end_points,
        smooth_window_length=smooth_window_length,
        smooth_polyorder=smooth_polyorder,
        smooth_enabled=smooth_enabled,
    )


def _load_truth_curves(truth_csv: Path, x: np.ndarray, flip: bool) -> dict[str, np.ndarray]:
    """Load Background Lab ground-truth curves aligned to the tuner's grid.

    The truth file must contain ``x``, ``background``, and ``signal``
    columns (the format written by Background Lab's CSV export).  Truth
    values are linearly interpolated onto the tuner's post-cut x grid and
    sign-flipped when the tuner flipped the working signal, so estimates
    and truth share the same orientation.  Smoothing is deliberately not
    applied here; the caller smooths the components with the tuner's
    Savitzky-Golay settings so the overlays compare like-for-like.

    Args:
        truth_csv: Path to the Background Lab CSV export.
        x: Post-cut x grid used by the tuner.
        flip: Whether the tuner inverted the working signal.

    Returns:
        Dict with ``background`` and ``signal`` arrays on the ``x`` grid.
    """
    if not truth_csv.exists():
        raise FileNotFoundError(f"Truth CSV not found: {truth_csv}")
    frame = pd.read_csv(truth_csv)
    missing = {"x", "background", "signal"} - set(frame.columns)
    if missing:
        raise ValueError(
            f"Truth CSV is missing required column(s): {sorted(missing)}. "
            "Expected the Background Lab export format: x, background, signal, total."
        )
    truth_x = pd.to_numeric(frame["x"], errors="coerce").to_numpy(dtype=float)
    truth_background = pd.to_numeric(frame["background"], errors="coerce").to_numpy(dtype=float)
    truth_signal = pd.to_numeric(frame["signal"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(truth_x) & np.isfinite(truth_background) & np.isfinite(truth_signal)
    if not np.any(valid):
        raise ValueError("Truth CSV contains no numeric x/background/signal data.")
    truth_x = truth_x[valid]
    order = np.argsort(truth_x)
    background = np.interp(x, truth_x[order], truth_background[valid][order])
    signal = np.interp(x, truth_x[order], truth_signal[valid][order])
    if flip:
        background = -background
        signal = -signal
    return {"background": background, "signal": signal}


def _load_curve_frame(input_file: Path) -> pd.DataFrame:
    suffix = input_file.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_file)
    if suffix in {".xls", ".xlsx"}:
        return pd.read_excel(input_file)
    raise ValueError("Unsupported input file format. Use CSV or Excel.")


def _resolve_curve_columns(
    frame: pd.DataFrame,
    x_column: str | None,
    y_column: str | None,
) -> tuple[str, str]:
    if x_column and y_column:
        if x_column not in frame.columns or y_column not in frame.columns:
            raise ValueError("Selected x/y columns are not present in the input file.")
        return x_column, y_column

    if len(frame.columns) > 2:
        return _select_curve_columns_gui(frame)

    preferred_pairs = [("V", "I"), ("x", "y"), ("potential", "current")]
    for x_name, y_name in preferred_pairs:
        if x_name in frame.columns and y_name in frame.columns:
            return x_name, y_name

    numeric_columns = [column for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column])]
    if len(numeric_columns) >= 2:
        return numeric_columns[0], numeric_columns[1]

    if len(frame.columns) >= 2:
        return str(frame.columns[0]), str(frame.columns[1])

    raise ValueError("Need at least two columns to identify a curve.")


def _select_curve_columns_gui(frame: pd.DataFrame) -> tuple[str, str]:
    """Prompt the user to choose the x and y columns from a dataframe."""
    columns = [str(column) for column in frame.columns]
    if len(columns) < 2:
        raise ValueError("Need at least two columns to identify a curve.")

    default_x, default_y = _suggest_curve_columns(columns)
    selection: dict[str, str] = {}

    print("[PROGRESS] Select the x and y columns in the dialog window.", flush=True)

    try:
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update_idletasks()

        dialog = Toplevel(root)
        dialog.title("Select SNIP Columns")
        dialog.resizable(False, False)
        dialog.transient(root)
        dialog.grab_set()
        dialog.attributes("-topmost", True)
        dialog.geometry(_center_dialog_geometry(root, 420, 170))

        x_var = StringVar(value=default_x)
        y_var = StringVar(value=default_y)

        container = ttk.Frame(dialog, padding=12)
        container.grid(row=0, column=0, sticky="nsew")

        ttk.Label(
            container,
            text="Select which columns to use as the x and y axes for SNIP tuning.",
            justify="left",
            wraplength=360,
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        ttk.Label(container, text="X column").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=4)
        x_combo = ttk.Combobox(container, textvariable=x_var, values=columns, state="readonly", width=32)
        x_combo.grid(row=1, column=1, sticky="ew", pady=4)

        ttk.Label(container, text="Y column").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=4)
        y_combo = ttk.Combobox(container, textvariable=y_var, values=columns, state="readonly", width=32)
        y_combo.grid(row=2, column=1, sticky="ew", pady=4)

        button_row = ttk.Frame(container)
        button_row.grid(row=3, column=0, columnspan=2, sticky="e", pady=(10, 0))

        def confirm_selection() -> None:
            x_choice = x_var.get().strip()
            y_choice = y_var.get().strip()
            if x_choice not in columns or y_choice not in columns:
                messagebox.showerror("Select Columns", "Please choose valid x and y columns.", parent=dialog)
                return
            if x_choice == y_choice:
                messagebox.showerror("Select Columns", "The x and y columns must be different.", parent=dialog)
                return

            selection["x"] = x_choice
            selection["y"] = y_choice
            dialog.destroy()

        def cancel_selection() -> None:
            dialog.destroy()

        ttk.Button(button_row, text="Cancel", command=cancel_selection).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(button_row, text="Use Selected Columns", command=confirm_selection).grid(row=0, column=1)

        dialog.protocol("WM_DELETE_WINDOW", cancel_selection)
        dialog.update_idletasks()
        x_combo.focus_set()
        root.deiconify()
        dialog.lift()
        root.wait_window(dialog)
        root.destroy()
    except Exception:
        return _select_curve_columns_cli(columns, default_x, default_y)

    if not selection:
        raise ValueError("SNIP tuning column selection was cancelled.")

    return selection["x"], selection["y"]


def _suggest_curve_columns(columns: list[str]) -> tuple[str, str]:
    """Choose a sensible default x/y pair for the column picker."""
    preferred_pairs = [("V", "I"), ("x", "y"), ("potential", "current")]
    for x_name, y_name in preferred_pairs:
        if x_name in columns and y_name in columns:
            return x_name, y_name

    return columns[0], columns[1]


def _center_dialog_geometry(root: Tk, width: int, height: int) -> str:
    """Return a centered geometry string for a Tk dialog."""
    root.update_idletasks()
    root_width = max(1, root.winfo_screenwidth())
    root_height = max(1, root.winfo_screenheight())
    x_position = max(0, int((root_width - width) / 2))
    y_position = max(0, int((root_height - height) / 2))
    return f"{width}x{height}+{x_position}+{y_position}"


def _select_curve_columns_cli(columns: list[str], default_x: str, default_y: str) -> tuple[str, str]:
    """Fallback text prompt when a GUI dialog cannot be shown."""
    print("[PROGRESS] GUI prompt unavailable; falling back to terminal selection.", flush=True)
    print("Available columns:", flush=True)
    for index, column in enumerate(columns, start=1):
        print(f"  {index}. {column}", flush=True)

    x_choice = input(f"Enter x column name [default: {default_x}]: ").strip() or default_x
    y_choice = input(f"Enter y column name [default: {default_y}]: ").strip() or default_y
    if x_choice not in columns or y_choice not in columns:
        raise ValueError("Selected x/y columns are not present in the input file.")
    if x_choice == y_choice:
        raise ValueError("The x and y columns must be different.")
    return x_choice, y_choice


def _load_settings_defaults(settings_json: Path | None) -> dict[str, int]:
    defaults: dict[str, int] = {
        "cut_start_points": 0,
        "cut_end_points": 0,
        "smooth_window_length": 17,
        "smooth_polyorder": 3,
        "baseline_expected_fwhm": 35,
        "rolling_ball_half_window": 0,
    }

    if settings_json is None:
        return defaults

    if not settings_json.exists():
        raise FileNotFoundError(f"Settings JSON not found: {settings_json}")

    payload = json.loads(settings_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Settings JSON must contain an object at the top level.")

    preprocess = payload.get("preprocess") if isinstance(payload.get("preprocess"), dict) else {}
    baseline = preprocess.get("baseline") if isinstance(preprocess.get("baseline"), dict) else {}
    snip = baseline.get("snip") if isinstance(baseline.get("snip"), dict) else {}
    rolling_ball = (
        baseline.get("rolling_ball") if isinstance(baseline.get("rolling_ball"), dict) else {}
    )
    mor = baseline.get("mor") if isinstance(baseline.get("mor"), dict) else {}
    defaults["cut_start_points"] = max(0, int(preprocess.get("cut_start_points", defaults["cut_start_points"])))
    defaults["cut_end_points"] = max(0, int(preprocess.get("cut_end_points", defaults["cut_end_points"])))
    defaults["smooth_window_length"] = max(
        3,
        int(preprocess.get("smooth_window_length", defaults["smooth_window_length"])),
    )
    defaults["smooth_polyorder"] = max(1, int(preprocess.get("smooth_polyorder", defaults["smooth_polyorder"])))
    defaults["baseline_expected_fwhm"] = max(
        1,
        int(snip.get("baseline_expected_fwhm", snip.get("expected_fwhm", defaults["baseline_expected_fwhm"]))),
    )
    rolling_ball_half_window_raw = (
        rolling_ball.get("half_window", mor.get("half_window", defaults["rolling_ball_half_window"]))
    )
    defaults["rolling_ball_half_window"] = (
        defaults["rolling_ball_half_window"]
        if rolling_ball_half_window_raw is None
        else max(0, int(rolling_ball_half_window_raw))
    )

    return defaults


def _load_moving_average_defaults(settings_json: Path | None) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "window_size": 10,
        "max_iter": 1000,
        "forward": True,
    }

    if settings_json is None or not settings_json.exists():
        return defaults

    payload = json.loads(settings_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Settings JSON must contain an object at the top level.")

    preprocess = payload.get("preprocess") if isinstance(payload.get("preprocess"), dict) else {}
    baseline = preprocess.get("baseline") if isinstance(preprocess.get("baseline"), dict) else {}
    moving_average = (
        baseline.get("moving_average") if isinstance(baseline.get("moving_average"), dict) else {}
    )

    defaults["window_size"] = max(1, int(moving_average.get("window_size", defaults["window_size"])))
    defaults["max_iter"] = max(1, int(moving_average.get("max_iter", defaults["max_iter"])))
    defaults["forward"] = bool(moving_average.get("forward", defaults["forward"]))
    return defaults


def _measure_dominant_peak(x: np.ndarray, corrected: np.ndarray, baseline: np.ndarray) -> dict[str, Any]:
    if len(x) < 3 or len(corrected) < 3:
        return _empty_peak_summary()

    peak_info = find_peaks_with_widths(
        x,
        corrected,
        lower_bound=float(np.min(x)),
        upper_bound=float(np.max(x)),
        width=1,
    )

    peak_indices = peak_info.get("peak_indices", np.asarray([], dtype=int))
    if len(peak_indices) == 0:
        selected_peak = int(np.nanargmax(corrected))
    else:
        peak_heights = peak_info["peak_heights"]
        selected_peak = int(peak_indices[int(np.nanargmax(peak_heights))])

    fwhm, _, left_edge, right_edge = peak_widths(corrected, [selected_peak], rel_height=0.5)
    fw01, _, _, _ = peak_widths(corrected, [selected_peak], rel_height=0.9)
    fw09, _, _, _ = peak_widths(corrected, [selected_peak], rel_height=0.1)

    left_idx = int(np.clip(round(float(left_edge[0])), 0, len(x) - 1))
    right_idx = int(np.clip(round(float(right_edge[0])), 0, len(x) - 1))
    if right_idx < left_idx:
        left_idx, right_idx = right_idx, left_idx

    peak_area = np.nan
    baseline_area = np.nan
    try:
        peak_area = float(integrate_simpson(x, corrected, left_idx, right_idx))
    except Exception:
        peak_area = np.nan

    try:
        baseline_area = float(integrate_simpson(x, baseline, left_idx, right_idx))
    except Exception:
        baseline_area = np.nan

    return {
        "peak_count": int(len(peak_indices)),
        "selected_peak_index": selected_peak,
        "selected_peak_potential": float(x[selected_peak]),
        "selected_peak_height": float(corrected[selected_peak]),
        "selected_peak_fwhm": float(fwhm[0]),
        "selected_peak_fw0p1m": float(fw01[0]),
        "selected_peak_fw0p9m": float(fw09[0]),
        "selected_peak_left_edge": left_idx,
        "selected_peak_right_edge": right_idx,
        "integrated_peak_area": peak_area,
        "integrated_baseline_area": baseline_area,
        "integrated_peak_minus_baseline": peak_area - baseline_area if np.isfinite(peak_area) and np.isfinite(baseline_area) else np.nan,
    }


def _empty_peak_summary() -> dict[str, Any]:
    return {
        "peak_count": 0,
        "selected_peak_index": np.nan,
        "selected_peak_potential": np.nan,
        "selected_peak_height": np.nan,
        "selected_peak_fwhm": np.nan,
        "selected_peak_fw0p1m": np.nan,
        "selected_peak_fw0p9m": np.nan,
        "selected_peak_left_edge": np.nan,
        "selected_peak_right_edge": np.nan,
        "integrated_peak_area": np.nan,
        "integrated_baseline_area": np.nan,
        "integrated_peak_minus_baseline": np.nan,
    }


def _write_curve_csv(path: Path, x_label: str, x: np.ndarray, y_label: str, y: np.ndarray) -> None:
    pd.DataFrame({x_label: x, y_label: y}).to_csv(path, index=False)


def _save_overlay_plot(
    path: Path,
    x: np.ndarray,
    first_curve: np.ndarray,
    second_curve: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    first_label: str,
    second_label: str,
    truth_curve: tuple[str, np.ndarray, str] | None = None,
    extra_curve: tuple[str, np.ndarray, str] | None = None,
) -> None:
    """Save a two-curve overlay, optionally with dashed truth and extra reference."""
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(x, first_curve, color="#2563eb", linewidth=1.8, label=first_label)
    axis.plot(x, second_curve, color="#dc2626", linewidth=1.8, label=second_label)
    if truth_curve is not None:
        truth_label, truth_values, truth_color = truth_curve
        axis.plot(
            x,
            np.asarray(truth_values, dtype=float),
            color=truth_color,
            linewidth=2.4,
            linestyle="--",
            label=truth_label,
            zorder=5,
        )
    if extra_curve is not None:
        extra_label, extra_values, extra_color = extra_curve
        axis.plot(
            x,
            np.asarray(extra_values, dtype=float),
            color=extra_color,
            linewidth=2.2,
            label=extra_label,
            zorder=4,
        )
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.legend(loc="best", frameon=True)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _save_multi_curve_plot(
    path: Path,
    x: np.ndarray,
    curves: list[dict[str, Any]],
    x_label: str,
    y_label: str,
    title: str,
    reference_curve: tuple[str, np.ndarray] | None = None,
    truth_curve: tuple[str, np.ndarray, str] | None = None,
    extra_curve: tuple[str, np.ndarray, str] | None = None,
) -> None:
    """Save a single overlay plot containing many corrected peak curves."""
    figure, axis = plt.subplots(figsize=(10, 6))
    cmap = plt.get_cmap("tab20")
    total = max(len(curves), 1)

    if reference_curve is not None:
        reference_label, reference_values = reference_curve
        axis.plot(
            x,
            np.asarray(reference_values, dtype=float),
            color="black",
            linewidth=2.8,
            label=reference_label,
            zorder=5,
        )

    if truth_curve is not None:
        truth_label, truth_values, truth_color = truth_curve
        axis.plot(
            x,
            np.asarray(truth_values, dtype=float),
            color=truth_color,
            linewidth=2.8,
            linestyle="--",
            label=truth_label,
            zorder=6,
        )

    if extra_curve is not None:
        extra_label, extra_values, extra_color = extra_curve
        axis.plot(
            x,
            np.asarray(extra_values, dtype=float),
            color=extra_color,
            linewidth=2.2,
            label=extra_label,
            zorder=5,
        )

    for index, item in enumerate(curves):
        color = cmap(index / max(total - 1, 1))
        axis.plot(
            x,
            np.asarray(item["curve"], dtype=float),
            color=color,
            linewidth=1.6,
            label=str(item["label"]),
        )

    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.legend(loc="best", frameon=True, fontsize=8)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def parse_int_list(value: str | None, fallback: list[int]) -> list[int]:
    """Parse a comma/space separated integer list from CLI text."""
    if value is None or not value.strip():
        return fallback

    parts = [part for part in re.split(r"[\s,;]+", value.strip()) if part]
    parsed = [int(part) for part in parts]
    return parsed or fallback


def _coerce_numeric_result_columns(results: pd.DataFrame) -> None:
    """Ensure analysis metrics stay numeric before CSV/XLSX export."""
    numeric_columns = [
        "cut_start_points",
        "cut_end_points",
        "smooth_window_length",
        "smooth_polyorder",
        "baseline_expected_fwhm",
        "rolling_ball_half_window",
        "effective_snip_half_window",
        "peak_count",
        "selected_peak_index",
        "selected_peak_potential",
        "selected_peak_height",
        "selected_peak_fwhm",
        "selected_peak_fw0p1m",
        "selected_peak_fw0p9m",
        "selected_peak_left_edge",
        "selected_peak_right_edge",
        "integrated_peak_area",
        "integrated_baseline_area",
        "integrated_peak_minus_baseline",
    ]

    for column_name in numeric_columns:
        if column_name in results.columns:
            results[column_name] = pd.to_numeric(results[column_name], errors="coerce")

"""Lightweight Savitzky-Golay smoothing tuning workflow for a single curve.

This module mirrors the SNIP tuning utility, but targets the main pipeline's
Savitzky-Golay smoother. It loads one curve, optionally asks the user to pick
the x/y columns, applies the same sign-normalization rule as the main
pipeline, sweeps candidate window-length and polynomial-order combinations,
and writes plots plus a summary table for each pairing.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import kurtosis, skew
from tkinter import Tk, StringVar, Toplevel, messagebox, ttk

from anasens.preprocess.cutoff import cut_points
from anasens.preprocess.smoothing import smooth_voltammogram


def run_savgol_tuning(
    input_file: Path,
    output_dir: Path,
    window_length_values: list[int] | None = None,
    polyorder_values: list[int] | None = None,
    settings_json: Path | None = None,
    x_column: str | None = None,
    y_column: str | None = None,
    cut_start_points: int | None = None,
    cut_end_points: int | None = None,
) -> pd.DataFrame:
    """Tune Savitzky-Golay smoothing parameters for one curve and persist outputs.

    Args:
        input_file: Curve file to analyze. CSV and Excel are supported.
        output_dir: Root folder for the tuning outputs.
        window_length_values: Candidate Savitzky-Golay window lengths.
        polyorder_values: Candidate Savitzky-Golay polynomial orders.
        settings_json: Optional preprocessing defaults JSON.
        x_column: Optional x-axis column name override.
        y_column: Optional y-axis column name override.
        cut_start_points: Optional override for leading-point cut.
        cut_end_points: Optional override for trailing-point cut.

    Returns:
        DataFrame with one row per parameter pair and residual summary metrics.
    """
    frame = _load_curve_frame(input_file)
    x_name, y_name = _resolve_curve_columns(frame, x_column, y_column)

    defaults = _load_settings_defaults(settings_json)
    default_window_values = [defaults["smooth_window_length"]]
    default_poly_values = [defaults["smooth_polyorder"]]
    cut_start = defaults["cut_start_points"] if cut_start_points is None else max(0, int(cut_start_points))
    cut_end = defaults["cut_end_points"] if cut_end_points is None else max(0, int(cut_end_points))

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
    processing_current = original.copy()
    if float(processing_current.sum()) < 0:
        processing_current = -processing_current

    window_values = window_length_values or default_window_values
    poly_values = polyorder_values or default_poly_values
    valid_pairings = _build_valid_savgol_pairings(window_values, poly_values, len(processing_current))
    if not valid_pairings:
        raise ValueError("No valid Savitzky-Golay window/polyorder pairings remain after filtering.")

    tuning_root = output_dir / input_file.stem
    tuning_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    overlay_by_polyorder: dict[int, list[dict[str, Any]]] = {}
    overlay_by_window: dict[int, list[dict[str, Any]]] = {}

    for window_length, polyorder, effective_window in valid_pairings:
        combo_name = f"window_{int(window_length)}_poly_{int(polyorder)}"
        combo_dir = tuning_root / combo_name
        combo_dir.mkdir(parents=True, exist_ok=True)

        smoothed = smooth_voltammogram(
            processing_current,
            window_length=int(window_length),
            polyorder=int(polyorder),
        )
        residuals = processing_current - smoothed
        fit_stats = _fit_gaussian_to_residuals(residuals)
        residual_ema = _compute_exponential_moving_average(residuals, decay_points=10)
        sse_window_x, sse_window_values = _compute_sliding_window_sse(
            x,
            residuals,
            window_size=effective_window,
        )

        row = {
            "input_file": str(input_file),
            "curve_name": input_file.stem,
            "x_column": x_name,
            "y_column": y_name,
            "cut_start_points": cut_start,
            "cut_end_points": cut_end,
            "window_length": int(window_length),
            "effective_window_length": int(effective_window),
            "polyorder": int(polyorder),
            "sse": float(np.sum(np.square(residuals))),
            "smoothed_max": float(np.max(smoothed)),
            "smoothed_min": float(np.min(smoothed)),
            "residual_mean": float(np.mean(residuals)),
            "residual_median": float(np.median(residuals)),
            "residual_std": float(np.std(residuals, ddof=0)),
            "residual_skew": float(skew(residuals, bias=False, nan_policy="omit")),
            "residual_kurtosis": float(kurtosis(residuals, bias=False, nan_policy="omit")),
            **fit_stats,
            "original_curve_csv": str(combo_dir / "original_curve.csv"),
        }
        rows.append(row)

        overlay_by_polyorder.setdefault(int(polyorder), []).append(
            {"label": f"window={int(window_length)}", "curve": smoothed}
        )
        overlay_by_window.setdefault(int(window_length), []).append(
            {"label": f"poly={int(polyorder)}", "curve": smoothed}
        )

        _write_curve_csv(combo_dir / "original_curve.csv", x_name, x, "original", original)
        _write_curve_csv(combo_dir / "smoothed_curve.csv", x_name, x, "smoothed", smoothed)
        _write_curve_csv(combo_dir / "residual_curve.csv", x_name, x, "residual", residuals)

        title = f"Savitzky-Golay tuning | window={int(window_length)} | polyorder={int(polyorder)}"
        _save_original_smoothed_plot(
            combo_dir / "original_smoothed_overlay.png",
            x,
            original,
            smoothed,
            x_name,
            "Current",
            title,
        )
        _save_residual_scatter_plot(
            combo_dir / "residual_scatter.png",
            x,
            residuals,
            x_name,
            "Residual",
            title,
        )
        _save_residual_ema_plot(
            combo_dir / "residual_ema.png",
            x,
            residuals,
            residual_ema,
            x_name,
            "Residual",
            title,
        )
        _save_sliding_sse_plot(
            combo_dir / "sliding_sse.png",
            sse_window_x,
            sse_window_values,
            x_name,
            title,
            window_size=effective_window,
        )
        _save_residual_histogram_plot(
            combo_dir / "residual_histogram.png",
            residuals,
            title,
            fit_stats,
        )

    for polyorder, curves in overlay_by_polyorder.items():
        _save_multi_curve_plot(
            tuning_root / f"all_windows_poly_{int(polyorder)}.png",
            x,
            curves,
            x_name,
            "Current",
            f"Savitzky-Golay tuning | all window lengths for polyorder={int(polyorder)}",
            reference_curve=("Original curve", original),
        )

    for window_length, curves in overlay_by_window.items():
        _save_multi_curve_plot(
            tuning_root / f"all_polyorders_window_{int(window_length)}.png",
            x,
            curves,
            x_name,
            "Current",
            f"Savitzky-Golay tuning | all polyorders for window={int(window_length)}",
            reference_curve=("Original curve", original),
        )

    results = pd.DataFrame(rows)
    _coerce_numeric_result_columns(results)

    results_path = tuning_root / "savgol_tuning_results.csv"
    results.to_csv(results_path, index=False)

    excel_path = tuning_root / "savgol_tuning_results.xlsx"
    results.to_excel(excel_path, index=False)
    return results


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
        dialog.title("Select Savitzky-Golay Columns")
        dialog.resizable(False, False)
        dialog.transient(root)
        dialog.grab_set()
        dialog.attributes("-topmost", True)
        dialog.geometry(_center_dialog_geometry(root, 440, 170))

        x_var = StringVar(value=default_x)
        y_var = StringVar(value=default_y)

        container = ttk.Frame(dialog, padding=12)
        container.grid(row=0, column=0, sticky="nsew")

        ttk.Label(
            container,
            text="Select which columns to use as the x and y axes for Savitzky-Golay tuning.",
            justify="left",
            wraplength=380,
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        ttk.Label(container, text="X column").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=4)
        x_combo = ttk.Combobox(container, textvariable=x_var, values=columns, state="readonly", width=34)
        x_combo.grid(row=1, column=1, sticky="ew", pady=4)

        ttk.Label(container, text="Y column").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=4)
        y_combo = ttk.Combobox(container, textvariable=y_var, values=columns, state="readonly", width=34)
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
        raise ValueError("Savitzky-Golay tuning column selection was cancelled.")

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
    screen_width = max(1, root.winfo_screenwidth())
    screen_height = max(1, root.winfo_screenheight())
    x_position = max(0, int((screen_width - width) / 2))
    y_position = max(0, int((screen_height - height) / 2))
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
    }

    if settings_json is None:
        return defaults

    if not settings_json.exists():
        raise FileNotFoundError(f"Settings JSON not found: {settings_json}")

    payload = json.loads(settings_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Settings JSON must contain an object at the top level.")

    preprocess = payload.get("preprocess") if isinstance(payload.get("preprocess"), dict) else {}
    defaults["cut_start_points"] = max(0, int(preprocess.get("cut_start_points", defaults["cut_start_points"])))
    defaults["cut_end_points"] = max(0, int(preprocess.get("cut_end_points", defaults["cut_end_points"])))
    defaults["smooth_window_length"] = max(
        3,
        int(preprocess.get("smooth_window_length", defaults["smooth_window_length"])),
    )
    defaults["smooth_polyorder"] = max(1, int(preprocess.get("smooth_polyorder", defaults["smooth_polyorder"])))

    return defaults


def _build_valid_savgol_pairings(
    window_values: list[int],
    poly_values: list[int],
    n_points: int,
) -> list[tuple[int, int, int]]:
    """Return only valid Savitzky-Golay window/polyorder pairings.

    Valid pairings must satisfy the SciPy rules enforced by the main smoother:
    - window length is odd
    - window length is at least 3
    - window length does not exceed the trace length
    - polyorder is at least 1
    - polyorder is strictly smaller than the window length
    """
    valid_pairings: list[tuple[int, int, int]] = []
    for window_length in window_values:
        raw_window = int(window_length)
        effective_window = _effective_savgol_window_length(raw_window, n_points)
        if effective_window < 3:
            continue

        for polyorder in poly_values:
            raw_polyorder = int(polyorder)
            if raw_polyorder < 1 or raw_polyorder >= effective_window:
                continue
            valid_pairings.append((raw_window, raw_polyorder, effective_window))

    return valid_pairings


def _effective_savgol_window_length(window_length: int, n_points: int) -> int:
    """Mirror the smoother's internal window normalization rules."""
    window = max(3, int(window_length))
    if window % 2 == 0:
        window += 1

    max_window = n_points if n_points % 2 == 1 else n_points - 1
    max_window = max(3, max_window)
    window = min(window, max_window)
    window = max(3, window)
    return window


def _fit_gaussian_to_residuals(residuals: np.ndarray) -> dict[str, float]:
    """Fit a Gaussian PDF to residuals for plotting and tabulation."""
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size == 0:
        return {
            "gaussian_mu": np.nan,
            "gaussian_sigma": np.nan,
            "gaussian_amplitude": np.nan,
        }

    density, bin_edges = np.histogram(
        residuals,
        bins=max(10, min(40, int(math.sqrt(residuals.size) * 3))),
        density=True,
    )
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    def gaussian(x_values: np.ndarray, amplitude: float, mu: float, sigma: float) -> np.ndarray:
        sigma = max(float(sigma), 1e-12)
        return amplitude * np.exp(-0.5 * ((x_values - mu) / sigma) ** 2)

    initial_mu = float(np.mean(residuals))
    initial_sigma = float(np.std(residuals, ddof=0))
    if not np.isfinite(initial_sigma) or initial_sigma <= 0:
        initial_sigma = 1e-12

    initial_amplitude = float(np.max(density)) if density.size else 1.0

    try:
        params, _ = curve_fit(
            gaussian,
            bin_centers,
            density,
            p0=[initial_amplitude, initial_mu, initial_sigma],
            maxfev=10000,
        )
        amplitude, mu, sigma = [float(value) for value in params]
    except Exception:
        amplitude, mu, sigma = initial_amplitude, initial_mu, initial_sigma

    return {
        "gaussian_mu": mu,
        "gaussian_sigma": abs(sigma) if np.isfinite(sigma) else np.nan,
        "gaussian_amplitude": amplitude,
    }


def _write_curve_csv(path: Path, x_label: str, x: np.ndarray, y_label: str, y: np.ndarray) -> None:
    pd.DataFrame({x_label: x, y_label: y}).to_csv(path, index=False)


def _save_original_smoothed_plot(
    path: Path,
    x: np.ndarray,
    original: np.ndarray,
    smoothed: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(x, original, color="#475569", linewidth=1.6, label="Original")
    axis.plot(x, smoothed, color="#2563eb", linewidth=2.0, label="Smoothed")
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.legend(loc="best", frameon=True)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _save_residual_scatter_plot(
    path: Path,
    x: np.ndarray,
    residuals: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.scatter(x, residuals, s=16, alpha=0.7, color="#d946ef", edgecolors="none")
    axis.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _save_residual_ema_plot(
    path: Path,
    x: np.ndarray,
    residuals: np.ndarray,
    residual_ema: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
) -> None:
    """Plot residuals with an exponential moving-average overlay."""
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.scatter(x, residuals, s=16, alpha=0.35, color="#d946ef", edgecolors="none", label="Residuals")
    axis.plot(x, residual_ema, color="#111827", linewidth=2.6, label="EMA residual trend")
    axis.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.5)
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.legend(loc="best", frameon=True)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _save_sliding_sse_plot(
    path: Path,
    x_starts: np.ndarray,
    sse_values: np.ndarray,
    x_label: str,
    title: str,
    window_size: int,
) -> None:
    """Plot sliding-window SSE against the x-value of the first point in each window."""
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(
        x_starts,
        sse_values,
        color="#0f172a",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label=f"Sliding SSE (window={int(window_size)})",
    )
    axis.set_title(title)
    axis.set_xlabel(f"{x_label} at window start")
    axis.set_ylabel("SSE")
    axis.legend(loc="best", frameon=True)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _save_residual_histogram_plot(
    path: Path,
    residuals: np.ndarray,
    title: str,
    fit_stats: dict[str, float],
) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    finite = np.asarray(residuals, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        axis.set_title(title)
        axis.text(0.5, 0.5, "No finite residuals available.", ha="center", va="center", transform=axis.transAxes)
        figure.tight_layout()
        figure.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(figure)
        return

    axis.hist(
        finite,
        bins=max(10, min(40, int(math.sqrt(finite.size) * 3))),
        density=True,
        alpha=0.55,
        color="#7c3aed",
        label="Residual density",
    )
    mu = fit_stats["gaussian_mu"]
    sigma = fit_stats["gaussian_sigma"]
    amplitude = fit_stats["gaussian_amplitude"]
    if np.isfinite(mu) and np.isfinite(sigma) and sigma > 0:
        x_grid = np.linspace(float(np.min(finite)), float(np.max(finite)), 300)
        y_grid = amplitude * np.exp(-0.5 * ((x_grid - mu) / sigma) ** 2)
        axis.plot(
            x_grid,
            y_grid,
            color="#111827",
            linewidth=2.0,
            label=f"Gaussian fit: mu={mu:.4g}, sigma={sigma:.4g}, amp={amplitude:.4g}",
        )

    axis.set_title(title)
    axis.set_xlabel("Residual")
    axis.set_ylabel("Density")
    axis.legend(loc="best", frameon=True)
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _compute_exponential_moving_average(values: np.ndarray, decay_points: int = 10) -> np.ndarray:
    """Return an EMA where the influence drops to about 1% after ``decay_points`` samples."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return data.copy()

    # Choose alpha so the weight of an observation is about 1% after the requested span.
    alpha = 1.0 - (0.01 ** (1.0 / max(1, int(decay_points))))
    alpha = float(np.clip(alpha, 0.0, 1.0))

    ema = np.empty_like(data, dtype=float)
    ema[0] = data[0]
    for index in range(1, data.size):
        ema[index] = alpha * data[index] + (1.0 - alpha) * ema[index - 1]
    return ema


def _compute_sliding_window_sse(
    x: np.ndarray,
    residuals: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute SSE over a sliding window and return the start x-values plus SSE values."""
    x_values = np.asarray(x, dtype=float)
    residual_values = np.asarray(residuals, dtype=float)
    window = max(1, min(int(window_size), residual_values.size))

    if residual_values.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    if window == residual_values.size:
        return np.asarray([float(x_values[0])], dtype=float), np.asarray([float(np.sum(np.square(residual_values)))], dtype=float)

    sse_values: list[float] = []
    x_starts: list[float] = []
    last_start = residual_values.size - window + 1
    for start in range(last_start):
        stop = start + window
        window_residuals = residual_values[start:stop]
        x_starts.append(float(x_values[start]))
        sse_values.append(float(np.sum(np.square(window_residuals))))

    return np.asarray(x_starts, dtype=float), np.asarray(sse_values, dtype=float)


def _save_multi_curve_plot(
    path: Path,
    x: np.ndarray,
    curves: list[dict[str, Any]],
    x_label: str,
    y_label: str,
    title: str,
    reference_curve: tuple[str, np.ndarray] | None = None,
) -> None:
    """Save a single overlay plot containing many smoothed curves."""
    figure, axis = plt.subplots(figsize=(10, 6))
    cmap = plt.get_cmap("tab20")
    total = max(len(curves), 1)

    if reference_curve is not None:
        reference_label, reference_values = reference_curve
        axis.plot(
            x,
            np.asarray(reference_values, dtype=float),
            color="black",
            linewidth=3.0,
            alpha=0.3,
            label=reference_label,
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


def _coerce_numeric_result_columns(results: pd.DataFrame) -> None:
    """Ensure analysis metrics stay numeric before CSV/XLSX export."""
    numeric_columns = [
        "cut_start_points",
        "cut_end_points",
        "window_length",
        "polyorder",
        "sse",
        "smoothed_max",
        "smoothed_min",
        "residual_mean",
        "residual_median",
        "residual_std",
        "residual_skew",
        "residual_kurtosis",
        "gaussian_mu",
        "gaussian_sigma",
        "gaussian_amplitude",
    ]

    for column_name in numeric_columns:
        if column_name in results.columns:
            results[column_name] = pd.to_numeric(results[column_name], errors="coerce")

"""Command-line interface for AnaSens2."""

from tkinter import Tk, filedialog
from pathlib import Path
from typing import Literal

import typer

from anasens.tuning.savgol_tuner import run_savgol_tuning
from anasens.tuning.snip_tuner import (
    parse_int_list,
    run_baseline_tuning,
    run_rolling_ball_tuning,
    run_snip_tuning,
)
from anasens.version import __version__

app = typer.Typer(help="AnaSens2 analysis pipeline CLI")


@app.callback()
def main(version: bool = typer.Option(False, "--version", help="Show package version and exit.")) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def gui() -> None:
    """Launch package GUI launcher."""
    from anasens.interfaces.gui_app import launch_gui

    launch_gui()


@app.command(name="tune_snip")
def tune_snip(
    input_file: Path | None = typer.Argument(None, help="Curve file to analyze (CSV or Excel). If omitted, a file picker opens."),
    output_dir: Path = typer.Option(Path("snip_tuning_output"), "--output-dir", "-o", help="Directory for plots, curves, and summary CSV."),
    settings_json: Path | None = typer.Option(None, "--settings-json", help="Optional preprocessing defaults JSON, such as standard_settings.JSON."),
    baseline_expected_fwhm: str | None = typer.Option(None, "--baseline-expected-fwhm", help="Comma/space-separated list of expected FWHM values to sweep."),
    compare_moving_average: bool = typer.Option(False, "--compare-moving-average/--no-compare-moving-average", help="Run one moving-average baseline comparison and include it in the aggregate plots."),
    moving_average_window_size: int | None = typer.Option(None, "--moving-average-window-size", help="Window size for the one-time moving-average comparison run."),
    moving_average_max_iter: int | None = typer.Option(None, "--moving-average-max-iter", help="Iteration cap for the one-time moving-average comparison run."),
    moving_average_forward: bool | None = typer.Option(None, "--moving-average-forward/--no-moving-average-forward", help="Sweep direction for the moving-average comparison. Defaults to the settings JSON value (true)."),
    truth_csv: Path | None = typer.Option(None, "--truth-csv", help="Optional Background Lab CSV export (x, background, signal, total) used to draw ground-truth reference lines in the overlay plots."),
    x_column: str | None = typer.Option(None, "--x-column", help="Optional x-axis column override."),
    y_column: str | None = typer.Option(None, "--y-column", help="Optional y-axis column override."),
    cut_start_points: int | None = typer.Option(None, "--cut-start-points", help="Override leading-point cut."),
    cut_end_points: int | None = typer.Option(None, "--cut-end-points", help="Override trailing-point cut."),
    smooth_enabled: bool = typer.Option(False, "--smooth/--no-smooth", help="Apply Savitzky-Golay smoothing before SNIP. Off by default; the raw (cut) curve is analyzed unless enabled."),
    smooth_window_length: int | None = typer.Option(None, "--smooth-window-length", help="Savitzky-Golay window length (only used with --smooth)."),
    smooth_polyorder: int | None = typer.Option(None, "--smooth-polyorder", help="Savitzky-Golay polynomial order (only used with --smooth)."),
) -> None:
    """Tune the SNIP baseline on one curve and write plots plus a summary table."""
    input_file = _resolve_input_file(input_file)
    fwhm_values = [max(1, value) for value in parse_int_list(baseline_expected_fwhm, [])]

    result = run_snip_tuning(
        input_file=input_file,
        output_dir=output_dir,
        baseline_expected_fwhm_values=fwhm_values,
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

    typer.echo(f"Wrote {len(result)} tuning row(s) to {output_dir / input_file.stem / 'snip_tuning_results.csv'}")


@app.command(name="tune_rolling_ball")
def tune_rolling_ball(
    input_file: Path | None = typer.Argument(None, help="Curve file to analyze (CSV or Excel). If omitted, a file picker opens."),
    output_dir: Path = typer.Option(Path("rolling_ball_tuning_output"), "--output-dir", "-o", help="Directory for plots, curves, and summary CSV."),
    settings_json: Path | None = typer.Option(None, "--settings-json", help="Optional preprocessing defaults JSON, such as standard_settings.JSON."),
    rolling_ball_half_window: str | None = typer.Option(None, "--rolling-ball-half-window", help="Comma/space-separated rolling-ball half-window values. Use 0 for auto-window."),
    compare_moving_average: bool = typer.Option(False, "--compare-moving-average/--no-compare-moving-average", help="Run one moving-average baseline comparison and include it in the aggregate plots."),
    moving_average_window_size: int | None = typer.Option(None, "--moving-average-window-size", help="Window size for the one-time moving-average comparison run."),
    moving_average_max_iter: int | None = typer.Option(None, "--moving-average-max-iter", help="Iteration cap for the one-time moving-average comparison run."),
    moving_average_forward: bool | None = typer.Option(None, "--moving-average-forward/--no-moving-average-forward", help="Sweep direction for the moving-average comparison. Defaults to the settings JSON value (true)."),
    truth_csv: Path | None = typer.Option(None, "--truth-csv", help="Optional Background Lab CSV export (x, background, signal, total) used to draw ground-truth reference lines in the overlay plots."),
    x_column: str | None = typer.Option(None, "--x-column", help="Optional x-axis column override."),
    y_column: str | None = typer.Option(None, "--y-column", help="Optional y-axis column override."),
    cut_start_points: int | None = typer.Option(None, "--cut-start-points", help="Override leading-point cut."),
    cut_end_points: int | None = typer.Option(None, "--cut-end-points", help="Override trailing-point cut."),
    smooth_enabled: bool = typer.Option(False, "--smooth/--no-smooth", help="Apply Savitzky-Golay smoothing before rolling-ball baseline. Off by default; the raw (cut) curve is analyzed unless enabled."),
    smooth_window_length: int | None = typer.Option(None, "--smooth-window-length", help="Savitzky-Golay window length (only used with --smooth)."),
    smooth_polyorder: int | None = typer.Option(None, "--smooth-polyorder", help="Savitzky-Golay polynomial order (only used with --smooth)."),
) -> None:
    """Tune the rolling-ball baseline on one curve and write plots plus a summary table."""
    input_file = _resolve_input_file(input_file)
    half_window_values = [max(0, value) for value in parse_int_list(rolling_ball_half_window, [])]

    result = run_rolling_ball_tuning(
        input_file=input_file,
        output_dir=output_dir,
        rolling_ball_half_window_values=half_window_values,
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

    typer.echo(f"Wrote {len(result)} tuning row(s) to {output_dir / input_file.stem / 'rolling_ball_tuning_results.csv'}")


@app.command(name="tune_baseline")
def tune_baseline(
    input_file: Path | None = typer.Argument(None, help="Curve file to analyze (CSV or Excel). If omitted, a file picker opens."),
    baseline_method: Literal["snip", "rolling_ball"] = typer.Option("snip", "--baseline-method", help="Baseline algorithm to tune."),
    output_dir: Path = typer.Option(Path("baseline_tuning_output"), "--output-dir", "-o", help="Directory for plots, curves, and summary CSV."),
    settings_json: Path | None = typer.Option(None, "--settings-json", help="Optional preprocessing defaults JSON, such as standard_settings.JSON."),
    baseline_values: str | None = typer.Option(None, "--baseline-values", help="Comma/space-separated baseline parameter values. SNIP expects expected FWHM, rolling-ball expects half-window values (0=auto)."),
    compare_moving_average: bool = typer.Option(False, "--compare-moving-average/--no-compare-moving-average", help="Run one moving-average baseline comparison and include it in the aggregate plots."),
    moving_average_window_size: int | None = typer.Option(None, "--moving-average-window-size", help="Window size for the one-time moving-average comparison run."),
    moving_average_max_iter: int | None = typer.Option(None, "--moving-average-max-iter", help="Iteration cap for the one-time moving-average comparison run."),
    moving_average_forward: bool | None = typer.Option(None, "--moving-average-forward/--no-moving-average-forward", help="Sweep direction for the moving-average comparison. Defaults to the settings JSON value (true)."),
    truth_csv: Path | None = typer.Option(None, "--truth-csv", help="Optional Background Lab CSV export (x, background, signal, total) used to draw ground-truth reference lines in the overlay plots."),
    x_column: str | None = typer.Option(None, "--x-column", help="Optional x-axis column override."),
    y_column: str | None = typer.Option(None, "--y-column", help="Optional y-axis column override."),
    cut_start_points: int | None = typer.Option(None, "--cut-start-points", help="Override leading-point cut."),
    cut_end_points: int | None = typer.Option(None, "--cut-end-points", help="Override trailing-point cut."),
    smooth_enabled: bool = typer.Option(False, "--smooth/--no-smooth", help="Apply Savitzky-Golay smoothing before baseline tuning. Off by default."),
    smooth_window_length: int | None = typer.Option(None, "--smooth-window-length", help="Savitzky-Golay window length (only used with --smooth)."),
    smooth_polyorder: int | None = typer.Option(None, "--smooth-polyorder", help="Savitzky-Golay polynomial order (only used with --smooth)."),
) -> None:
    """Tune SNIP or rolling-ball using one command by selecting --baseline-method."""
    input_file = _resolve_input_file(input_file)
    raw_values = parse_int_list(baseline_values, [])
    parsed_values = [max(1, value) for value in raw_values] if baseline_method == "snip" else [max(0, value) for value in raw_values]

    result = run_baseline_tuning(
        input_file=input_file,
        output_dir=output_dir,
        baseline_method=baseline_method,
        baseline_parameter_values=parsed_values,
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

    typer.echo(
        f"Wrote {len(result)} tuning row(s) to {output_dir / input_file.stem / f'{baseline_method}_tuning_results.csv'}"
    )


@app.command(name="tune_savgol")
def tune_savgol(
    input_file: Path | None = typer.Argument(None, help="Curve file to analyze (CSV or Excel). If omitted, a file picker opens."),
    output_dir: Path = typer.Option(Path("savgol_tuning_output"), "--output-dir", "-o", help="Directory for plots, curves, and summary CSV."),
    settings_json: Path | None = typer.Option(None, "--settings-json", help="Optional preprocessing defaults JSON, such as standard_settings.JSON."),
    window_length: str | None = typer.Option(None, "--window-length", help="Comma/space-separated list of Savitzky-Golay window lengths to sweep."),
    polyorder: str | None = typer.Option(None, "--polyorder", help="Comma/space-separated list of Savitzky-Golay polynomial orders to sweep."),
    x_column: str | None = typer.Option(None, "--x-column", help="Optional x-axis column override."),
    y_column: str | None = typer.Option(None, "--y-column", help="Optional y-axis column override."),
    cut_start_points: int | None = typer.Option(None, "--cut-start-points", help="Override leading-point cut."),
    cut_end_points: int | None = typer.Option(None, "--cut-end-points", help="Override trailing-point cut."),
) -> None:
    """Tune the Savitzky-Golay smoother on one curve and write plots plus a summary table."""
    input_file = _resolve_input_file(input_file)
    window_values = parse_int_list(window_length, [])
    poly_values = parse_int_list(polyorder, [])

    result = run_savgol_tuning(
        input_file=input_file,
        output_dir=output_dir,
        window_length_values=window_values,
        polyorder_values=poly_values,
        settings_json=settings_json,
        x_column=x_column,
        y_column=y_column,
        cut_start_points=cut_start_points,
        cut_end_points=cut_end_points,
    )

    typer.echo(f"Wrote {len(result)} tuning row(s) to {output_dir / input_file.stem / 'savgol_tuning_results.csv'}")


@app.command(name="background_lab")
def background_lab() -> None:
    """Launch Background Lab: build synthetic background + signal curves."""
    from anasens.tuning.background_mini_app import main as background_lab_main

    background_lab_main()


def _resolve_input_file(input_file: Path | None) -> Path:
    """Return a curve file from the CLI argument or a native file picker."""
    if input_file is not None:
        return input_file

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected_path = filedialog.askopenfilename(
        title="Select curve file for SNIP tuning",
        filetypes=[
            ("Curve files", "*.csv *.xls *.xlsx"),
            ("CSV", "*.csv"),
            ("Excel", "*.xls *.xlsx"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()

    if not selected_path:
        typer.echo("No curve file selected.")
        raise typer.Exit(code=1)

    return Path(selected_path)


if __name__ == "__main__":
    app()

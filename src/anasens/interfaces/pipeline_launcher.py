"""Internal subprocess entrypoint for GUI-triggered pipeline execution.

The Qt GUI shell (:class:`~anasens.interfaces.gui_app.AnaSensWindow`)
spawns this module as a separate process so the analysis work runs
out-of-process and cannot block the event loop.  All parameters are
passed via command-line arguments; progress updates are printed to
stdout and read back by the GUI's ``QProcess`` connection.

Usage (invoked internally by the GUI, not by end users)::

    python -m anasens.interfaces.pipeline_launcher \\
        --input-folder /data/session.json \\
        --input-source json \\
        --analysis-mode single \\
        --smooth-window-length 21
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anasens.config import (
    PeakTaggingConfig,
    PeakTagWindowConfig,
    PipelineConfig,
    PreprocessConfig,
    VisualizationConfig,
)
from anasens.pipeline.runner import run_pipeline  # noqa: F401 – re-exported for subprocess entrypoint


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for pipeline subprocess invocation.

    Returns:
        argparse.ArgumentParser: Configured parser with all pipeline
        parameters exposed as ``--flag`` arguments.
    """
    parser = argparse.ArgumentParser(description="Run native analysis pipeline from GUI request.")

    # ── Input configuration ─────────────────────────────────────────────────
    parser.add_argument("--input-folder", required=True,
                        help="Path to input file or directory.")
    parser.add_argument("--input-source", choices=["legacy_csv", "json", "pssession"],
                        default="legacy_csv",
                        help="Data source format selector.")
    parser.add_argument("--analysis-mode", choices=["single", "batch"], required=True,
                        help="Single-measurement or batch-folder mode.")

    # ── Cut stage ────────────────────────────────────────────────────────────
    # --cutoff-points is the legacy single-sided cut argument kept for
    # backward compatibility; --cut-start-points takes precedence when set.
    parser.add_argument("--cutoff-points", type=int, default=0)
    parser.add_argument("--cut-start-points", type=int, default=None)
    parser.add_argument("--cut-end-points", type=int, default=0)
    parser.add_argument("--post-cut-start-points", type=int, default=0)
    parser.add_argument("--post-cut-end-points", type=int, default=0)

    # ── Smoothing stage ───────────────────────────────────────────────────
    parser.add_argument("--smooth-window-length", type=int, default=17)
    parser.add_argument("--smooth-polyorder", type=int, default=3)

    # ── Baseline stage ───────────────────────────────────────────────────
    parser.add_argument("--baseline-algo", choices=["snip", "rolling_ball", "moving_average"], default="snip")
    parser.add_argument("--baseline-snip-expected-fwhm", type=int, default=35)
    parser.add_argument("--baseline-rolling-ball-half-window", type=int, default=0)
    parser.add_argument("--baseline-moving-average-window-size", type=int, default=10)
    parser.add_argument("--baseline-moving-average-forward",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--baseline-moving-average-max-iter", type=int, default=1000)

    # ── Visualization flags ───────────────────────────────────────────────
    parser.add_argument("--pairplot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--drift-2d", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--drift-1d", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overlay-scans", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preprocessing-overview", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--peak-tagging", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--peak-tag-windows-json", type=str, default="")
    return parser


def main() -> None:
    """Parse CLI arguments, build :class:`~anasens.config.PipelineConfig`, and run the pipeline.

    This function is the ``__main__`` entry point when the module is
    executed as a subprocess by the GUI shell.
    """
    args = _build_parser().parse_args()

    # Resolve cut_start: prefer the explicit flag; fall back to legacy cutoff.
    cut_start = args.cut_start_points
    if cut_start is None:
        cut_start = args.cutoff_points

    # Assemble the typed configuration object from parsed CLI arguments.
    peak_windows: list[PeakTagWindowConfig] = []
    if args.peak_tag_windows_json:
        raw_windows = json.loads(args.peak_tag_windows_json)
        if not isinstance(raw_windows, list):
            raise ValueError("--peak-tag-windows-json must decode to a list.")
        for raw_window in raw_windows:
            if not isinstance(raw_window, dict):
                continue
            peak_windows.append(
                PeakTagWindowConfig(
                    name=str(raw_window.get("name", "")).strip(),
                    min_location=float(raw_window.get("min_location", 0.0)),
                    max_location=float(raw_window.get("max_location", 0.0)),
                )
            )

    config = PipelineConfig(
        input_path=Path(args.input_folder),
        input_source=str(args.input_source),
        analysis_mode=args.analysis_mode,
        preprocess=PreprocessConfig(
            cut_start_points=max(0, int(cut_start)),
            cut_end_points=max(0, int(args.cut_end_points)),
            post_cut_start_points=max(0, int(args.post_cut_start_points)),
            post_cut_end_points=max(0, int(args.post_cut_end_points)),
            smooth_window_length=max(3, int(args.smooth_window_length)),
            smooth_polyorder=max(1, int(args.smooth_polyorder)),
            baseline_algo=str(args.baseline_algo),
            baseline_snip_expected_fwhm=max(1, int(args.baseline_snip_expected_fwhm)),
            baseline_rolling_ball_half_window=max(0, int(args.baseline_rolling_ball_half_window)),
            baseline_moving_average_window_size=max(1, int(args.baseline_moving_average_window_size)),
            baseline_moving_average_forward=bool(args.baseline_moving_average_forward),
            baseline_moving_average_max_iter=max(1, int(args.baseline_moving_average_max_iter)),
        ),
        visualization=VisualizationConfig(
            pairplot=bool(args.pairplot),
            drift_2d=bool(args.drift_2d),
            drift_1d=bool(args.drift_1d),
            overlay_scans=bool(args.overlay_scans),
            preprocessing_overview=bool(args.preprocessing_overview),
        ),
        peak_tagging=PeakTaggingConfig(
            enabled=bool(args.peak_tagging),
            windows=[window for window in peak_windows if window.name],
        ),
    )
    run_pipeline(config=config)


if __name__ == "__main__":
    main()

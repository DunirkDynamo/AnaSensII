"""Quick CLI utility: run the moving-average baseline on one curve and plot it.

Opens a file navigator when no path is given, loads the data into a
pandas DataFrame, lets you pick the x/y columns, passes y to Ekidna's
moving-average baseline (through the same wrapper the pipeline uses),
and plots the returned baseline plus the corrected trace.

Usage:
    python scripts/plot_moving_average.py [data.csv] [--window-size 35]
        [--max-iter 1000] [--forward | --no-forward]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tkinter import Tk, filedialog

import matplotlib.pyplot as plt
import pandas as pd

from anasens.preprocess.baseline import baseline_subtraction
from anasens.tuning.snip_tuner import _load_curve_frame, _resolve_curve_columns


def _pick_file() -> Path:
    """Open a native file navigator and return the selected data file."""
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Select curve file for moving-average baseline",
        filetypes=[
            ("Curve files", "*.csv *.xls *.xlsx"),
            ("CSV", "*.csv"),
            ("Excel", "*.xls *.xlsx"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    if not selected:
        raise SystemExit("No file selected.")
    return Path(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", nargs="?", type=Path, default=None)
    parser.add_argument("--window-size", type=int, default=35)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--forward", dest="forward", action="store_true", default=True)
    parser.add_argument("--no-forward", dest="forward", action="store_false")
    parser.add_argument("--x-column", default=None)
    parser.add_argument("--y-column", default=None)
    args = parser.parse_args()

    input_file = args.input_file if args.input_file is not None else _pick_file()
    frame = _load_curve_frame(input_file)
    x_name, y_name = _resolve_curve_columns(frame, args.x_column, args.y_column)

    clean = pd.DataFrame(
        {"x": pd.to_numeric(frame[x_name], errors="coerce"),
         "y": pd.to_numeric(frame[y_name], errors="coerce")}
    ).dropna()
    x = clean["x"].to_numpy(dtype=float)
    y = clean["y"].to_numpy(dtype=float)

    corrected, baseline = baseline_subtraction(
        x,
        y,
        algo="moving_average",
        moving_average_window_size=args.window_size,
        moving_average_forward=args.forward,
        moving_average_max_iter=args.max_iter,
    )

    figure, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax_top.plot(x, y, color="#2563eb", lw=1.5, label="Original")
    ax_top.plot(x, baseline, color="#dc2626", lw=1.8, label="Baseline (returned)")
    ax_top.set_ylabel(y_name)
    ax_top.set_title(
        f"Moving-average baseline | window={args.window_size} | "
        f"max_iter={args.max_iter} | forward={args.forward}"
    )
    ax_top.legend(loc="best")
    ax_top.grid(True, alpha=0.25)

    ax_bottom.plot(x, corrected, color="#059669", lw=1.5, label="Corrected (y - baseline)")
    ax_bottom.axhline(0.0, color="black", lw=0.8, alpha=0.4)
    ax_bottom.set_xlabel(x_name)
    ax_bottom.set_ylabel("Corrected")
    ax_bottom.legend(loc="best")
    ax_bottom.grid(True, alpha=0.25)

    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

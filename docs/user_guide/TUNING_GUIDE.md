# Tuning Guide

This guide covers the lightweight tuning utilities in the `anasens` CLI:

- `anasens tune_snip` for baseline tuning
- `anasens tune_rolling_ball` for baseline tuning
- `anasens tune_baseline` for baseline tuning with method selection (`snip` or `rolling_ball`)
- `anasens tune_savgol` for Savitzky-Golay smoothing tuning
- `anasens background_lab` for building synthetic background + signal curves

Both tuning programs are designed to work on a single curve file at a time and write a dedicated output folder containing plots, CSV summaries, and XLSX summaries. Background Lab is a standalone GUI mini-app used to *create* artificial curves for testing the tuning and baseline algorithms.

## Common behavior

Both tuning programs share these behaviors:

- If you do not provide an input file on the command line, a file picker opens.
- If the selected file has more than two columns and you do not explicitly pass `--x-column` and `--y-column`, a small chooser dialog appears so you can select the x and y columns.
- If the net current of the curve is negative, the internal working signal is flipped before smoothing or baseline estimation, while the raw curve is preserved for output.
- Results are written into a subfolder named after the input file stem.

## 1) Baseline tuning (SNIP and rolling-ball)

Use baseline tuning when you want to explore baseline subtraction parameters for either:

- SNIP (`baseline_method=snip`)
- rolling-ball (`baseline_method=rolling_ball`)

You can run either dedicated commands or the unified method-select command:

```bash
anasens tune_snip path\to\curve.csv --settings-json standard_settings.JSON
anasens tune_rolling_ball path\to\curve.csv --settings-json standard_settings.JSON
anasens tune_baseline path\to\curve.csv --baseline-method snip --settings-json standard_settings.JSON
anasens tune_baseline path\to\curve.csv --baseline-method rolling_ball --settings-json standard_settings.JSON
```

### Parameters

All baseline tuning commands share a common structure.

### Shared parameters (SNIP and rolling-ball)

**Input and output**

- `curve_file` (positional): the CSV or Excel curve file to analyze. If omitted, a file picker opens.
- `--output-dir, -o`: root directory for plots, per-parameter curves, and summary tables. Each run writes a subfolder named after the input file stem.
- `--settings-json`: optional preprocessing defaults file such as `standard_settings.JSON`. Provides fallback values for cut points, smoothing parameters, and baseline defaults (`preprocess.baseline.snip.*` and `preprocess.baseline.rolling_ball.*`).

**Preprocessing**

- `--cut-start-points`: trim this many points from the start of the curve before analysis.
- `--cut-end-points`: trim this many points from the end of the curve before analysis.
- `--smooth / --no-smooth`: apply Savitzky-Golay smoothing before baseline subtraction. Off by default — the raw (cut) curve is analyzed unless you enable it.
- `--smooth-window-length`: Savitzky-Golay window (only used with `--smooth`).
- `--smooth-polyorder`: Savitzky-Golay polynomial order (only used with `--smooth`).

**Moving-average comparison**

- `--compare-moving-average / --no-compare-moving-average`: run one moving-average baseline comparison alongside the baseline-method sweep.
- `--moving-average-window-size`: window size for the comparison run.
- `--moving-average-max-iter`: iteration cap for the comparison run.
- `--moving-average-forward / --no-moving-average-forward`: sweep direction for the comparison. Defaults to the settings JSON value (`true` in `standard_settings.JSON`).

**Ground truth**

- `--truth-csv`: optional Background Lab CSV export (`x, background, signal, total` columns) providing ground-truth curves. When given, every overlay plot gains dashed reference lines for the true background and true signal.

**Column selection**

- `--x-column`: explicit x-axis column name.
- `--y-column`: explicit y-axis column name.

### Method-specific sweep parameters

**SNIP**

- Dedicated command: `anasens tune_snip`
- Sweep argument: `--baseline-expected-fwhm`
- Meaning: expected peak width in data points; this is converted internally to SNIP `max_half_window ~ FWHM/2`.

**rolling-ball**

- Dedicated command: `anasens tune_rolling_ball`
- Sweep argument: `--rolling-ball-half-window`
- Meaning: rolling-ball half-window in data points.
  - `0` means auto-window selection by pybaselines.
  - Positive integers force a fixed half-window.

**Unified command (`tune_baseline`)**

- Choose method with `--baseline-method snip|rolling_ball`
- Pass sweep values with `--baseline-values`
  - For SNIP, values are expected FWHM values.
  - For rolling-ball, values are half-window values (`0` allowed for auto).

### Example

```bash
anasens tune_snip path\to\curve.csv \
  --settings-json standard_settings.JSON \
  --baseline-expected-fwhm 15,25,35 \
  --compare-moving-average \
  --moving-average-window-size 5 \
  --moving-average-max-iter 2000
```

```bash
anasens tune_rolling_ball path\to\curve.csv \
  --settings-json standard_settings.JSON \
  --rolling-ball-half-window 0,15,30 \
  --compare-moving-average
```

```bash
anasens tune_baseline path\to\curve.csv \
  --baseline-method rolling_ball \
  --baseline-values 0,20,40 \
  --settings-json standard_settings.JSON
```

When `--compare-moving-average` is enabled, the tuner runs the moving-average baseline once on the same smoothed trace and adds that result to the `all_parameter_combination_*` overlay plots.

### Ground-truth mode

When `--truth-csv` points at a Background Lab export, the tuner knows the true background and true signal, so every overlay plot shows estimate vs. truth directly:

- `original_baseline_overlay.png` and `all_parameter_combination_baseline_overlays.png` gain the true background as a thick dashed pink line.
- `peak_baseline_overlay.png` and `all_parameter_combination_peak_overlays.png` gain the true signal as a thick dashed cyan line.

The truth curves are interpolated onto the tuner's post-cut x grid, sign-flipped when the tuner flips a negative-going measurement, and — only when `--smooth` is enabled — smoothed with the same Savitzky-Golay settings as the measurement. That last step matters when smoothing is on: the SNIP estimates then come from the smoothed trace, and a wide smoothing window attenuates narrow peaks, so smoothing the truth identically keeps the comparison honest (SG is linear, so smoothing the components equals smoothing their sum).

### Choosing SNIP values

The tuner's `--baseline-expected-fwhm` is converted internally into the SNIP `max_half_window` control as `max_half_window = FWHM / 2`, so the guidance below applies directly: setting `--baseline-expected-fwhm W` is equivalent to setting `max_half_window ≈ W/2`.

### `max_half_window`
Controls the maximum width of features that SNIP can identify and remove as peaks. It is specified in data points (samples), not physical x-axis units.

Choose this parameter based on the width of the widest peak you want removed from the baseline.

As a starting estimate:

\[
\texttt{max\_half\_window}
\approx \frac{W_{\max}}{2}
\]
where \(W_{\max}\) is the width, in samples, of the widest peak of interest.

Practical guidance:

- A smaller value limits SNIP to removing narrower features.
- A larger value allows SNIP to remove broader features.
- Values that are too small may leave broad peaks partially incorporated into the baseline.
- Values that are too large may cause broad baseline structures to be incorrectly identified as part of the signal.
If the appropriate value is unknown, start by estimating the width of the widest analytical peak and use approximately half that width. Inspect the resulting baseline and adjust as necessary.

Important: The parameter represents a characteristic feature scale, not a strict maximum peak width. The actual result also depends on peak shape, baseline curvature, and the other SNIP settings. Note also that SNIP struggles for concave-down baselines (i.e. slow logarithmic rises or rises to horizontal asymptotes).

### Choosing rolling-ball values

Rolling-ball uses a morphological half-window scale in samples.

- Smaller half-window values track finer local structure.
- Larger half-window values produce broader, smoother baseline envelopes.
- `0` delegates half-window selection to pybaselines auto optimization.

Practical approach:

1. Include `0` in your sweep to see the auto-selected behavior.
2. Sweep a few fixed values around your expected baseline feature scale (for example `10,20,40`).
3. Compare `original_baseline_overlay.png` and aggregate baseline overlays to choose the most physically plausible baseline.

### Outputs

For each parameter value, baseline tuning writes:

- `original_curve.csv`
- `baseline_curve.csv`
- `peak_curve.csv`
- `peak_baseline_overlay.png`
- `original_baseline_overlay.png`

It also writes summary files named by method:

- `snip_tuning_results.csv` and `snip_tuning_results.xlsx`
- `rolling_ball_tuning_results.csv` and `rolling_ball_tuning_results.xlsx`

The tuning folder also includes aggregate overlay plots for all parameter combinations. When the moving-average comparison is enabled, its curves and overlays live in a `moving_average_comparison/` subfolder. When `--smooth` is enabled, the aggregate baseline overlays plot also shows the smoothed measurement curve (the actual SNIP input) as a purple line.

## 2) Savitzky-Golay tuning

Use Savitzky-Golay tuning when you want to study smoothing behavior directly.

```bash
anasens tune_savgol path\to\curve.csv --settings-json standard_settings.JSON
```

### Parameters

- `--window-length`: comma- or space-separated list of smoothing window lengths.
- `--polyorder`: comma- or space-separated list of polynomial orders.
- `--x-column`: explicit x-axis column name.
- `--y-column`: explicit y-axis column name.
- `--cut-start-points`: trim points from the start of the curve before analysis.
- `--cut-end-points`: trim points from the end of the curve before analysis.

### Example

```bash
anasens tune_savgol path\to\curve.csv \
  --window-length 11,15,21 \
  --polyorder 2,3,4
```

### Valid pairing rules

The tuner only evaluates valid Savitzky-Golay pairings:

- `window_length` must be odd after normalization.
- `window_length` must be at least 3.
- `window_length` cannot exceed the trace length.
- `polyorder` must be at least 1.
- `polyorder` must be strictly less than the effective window length.

### Outputs

For each valid window/polyorder pair, Savitzky-Golay tuning writes:

- `original_curve.csv`
- `smoothed_curve.csv`
- `residual_curve.csv`
- `original_smoothed_overlay.png`
- `residual_scatter.png`
- `residual_ema.png` (exponential moving average of the residuals)
- `sliding_sse.png` (sliding-window sum of squared residuals)
- `residual_histogram.png`

It also writes summary files:

- `savgol_tuning_results.csv`
- `savgol_tuning_results.xlsx`

The tuning folder also includes grouped overlay plots:

- all window lengths for each fixed polyorder
- all polyorders for each fixed window length

## 3) Background Lab

Background Lab is a standalone GUI mini-app for building artificial curves to test baseline-subtraction and smoothing algorithms. The measurement curve is the sum of a user-designed background and a user-designed signal.

```bash
anasens background_lab
```

### Why build artificial curves?

With a real measurement you never know the true background or the true peak — every baseline algorithm's output is a guess you judge by eye. Background Lab inverts that: you design the background and the signal yourself, so the ground truth is known exactly. That turns tuning from "does this look plausible?" into "does the estimate match the truth?":

- Sweep SNIP expected-FWHM values and see which ones track the true background instead of the one that merely looks smooth.
- Compare SNIP against the moving-average baseline on a background whose shape you control (polynomial drift, sinusoidal wobble, exponential edge, piecewise jumps).
- Check whether the Savitzky-Golay settings distort a narrow peak by comparing smoothed vs. known signal.

### Workflow with the tuners

1. In Background Lab, build the background and signal, then **Save Curves as CSV**. The file has `x, background, signal, total` columns.
2. Run the baseline tuner on the summed curve, passing the same file as ground truth:

```bash
anasens tune_baseline background_lab_curve.csv \
  --baseline-method snip \
  --baseline-values 15,25,35 \
  --x-column x --y-column total \
  --truth-csv background_lab_curve.csv
```

3. The overlay plots now include dashed truth lines, so each candidate parameterization can be judged against the known answer. The summary table's `selected_peak_fwhm` and area metrics can likewise be compared against the peak you designed.

You can repeat the same workflow for rolling-ball by changing `--baseline-method rolling_ball` and supplying half-window values via `--baseline-values` (or using `tune_rolling_ball --rolling-ball-half-window ...`).

The same CSV works as input for `tune_savgol` (`--x-column x --y-column total`) when you want to study smoothing behavior on a known curve.

### How the app works

- Set the x-axis range (`x min`, `x max`) and choose the sampling via `grid by`: either a **number of points** or a fixed **sample spacing** (exact x step, emulating an instrument with finite sampling speed). One value covers the whole curve because background and signal share the same x grid. The grid always starts at `x min` and the last point never exceeds `x max`; the disabled box continuously shows the derived quantity (resulting spacing for a point count, or resulting point count for a spacing).
- **Add Feature** (background) opens a dropdown of background models; **Add Peak** (signal) opens the peak models. Each new feature gets an editable parameter row.
- **Update Plots** re-evaluates everything and redraws the two plots:
  - components overlay with signal on the left y-axis and background on the right y-axis; each individual background feature is also drawn as a faded component curve (alpha 0.5) on the background axis, using the same normalisation as the total so the components visually sum to it
  - the summed total curve
- **See Background Features** / **See Signal Features** open a checkbox list of everything added, with Select all / Unselect all and Delete selected.

### Background features

- Polynomial (any order 0–8; tune each coefficient)
- Asymptotic rise `A*(1 - exp(-a*x))`
- Sinusoid `A*sin(2*pi*x/wavelength + phase)` — the row shows how many periods the wavelength gives across the region's x span
- Logarithmic rise `A*ln(1 + a*x)`
- Exponential decay `A*exp(-a*x)`
- Exponential rise `A*exp(a*x)`
- Custom expression — free-form LaTeX or plain math (e.g. `A * x**2 + b * sin(x)`), same style as the curve fitting module's custom models. `x` is the region-local variable; every other name becomes a tunable parameter you add in the feature row.
- Optional Gaussian noise (sigma in absolute current units, fixed seed for reproducibility)

Every background feature also has a **shift** parameter that translates its argument: the feature is evaluated as `f(x - shift)`, so `shift = -5` manifests as `f(x + 5)`. The shift applies within the region-local coordinate.

Background features are evaluated on a region-local coordinate (`xi = x - region_start`), so coefficients stay well-scaled regardless of the absolute x range. The finished deterministic shape is rescaled so its maximum equals the "Background max (adjusted)" value; noise is added after that scaling.

### Piecewise backgrounds

Tick **Piecewise background** to reveal the **Regions** count and the internal-boundary editors. The "Add features to" selector picks which region new features land in. Jumps at region boundaries are allowed by design — it is up to the user to make the composite sensible.

### Signal features

- Symmetric peak (Gaussian: height, center, sigma)
- Forward-skewed peak (split Gaussian, wider right tail)
- Backward-skewed peak (split Gaussian, wider left tail)

Skewed peaks use independent left/right widths (`sigma left`, `sigma right`), so any skew strength can be tuned after adding.

### Export

- **Save Curves as CSV** writes `x, background, signal, total` columns — directly usable as input for `tune_snip` / `tune_savgol`.
- **Save Peak Summary** writes a JSON file describing every designed component: each peak's parameters with its analytical true FWHM (`2*sqrt(2*ln2)*sigma` for Gaussians, `sqrt(2*ln2)*(sigma_left + sigma_right)` for split Gaussians) under `peaks`, and each background feature's type and parameters (including its piecewise region, and periods-in-region for sinusoids) under `background_features`. Compare peak widths against the `selected_peak_fwhm` column in the SNIP tuner's results table. Note: the analytical widths describe each isolated peak — heavily overlapping peaks can measure wider in the summed signal.
- **Save Recipe** / **Load Recipe** store the whole design as JSON so backgrounds are reproducible.

## 4) Recommended workflow

1. Start with a narrow parameter sweep.
2. Review the summary table for residual behavior and smoothness.
3. Inspect the overlay plots to confirm the shape looks physically reasonable.
4. Tighten the sweep around the best-looking region.

## 5) Practical notes

- If the curve has many columns, always verify the chosen x and y columns in the selection dialog.
- For SG smoothing, very large polynomial orders can produce unstable or visually odd results even if they are technically valid.
- For baseline work, the SNIP tuner is generally more useful when peak separation matters more than exact noise preservation.

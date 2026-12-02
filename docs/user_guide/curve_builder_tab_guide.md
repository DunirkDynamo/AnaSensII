# Curve Builder Tab User Guide

This guide explains the Curve Builder tab workflow and controls from a user
perspective. It focuses on tab usage and practical operation.

For deeper theory and uncertainty math, also see:

- curve_builder_module_overview.md
- curve_builder_uncertainty_guide.md
- delta_method_ci_pi.md

## 1) Purpose of the tab

The Curve Builder tab is used to:

- load tabular calibration data
- choose x/y axes and optional row filtering
- fit calibration models
- compute and visualize uncertainty intervals
- inspect fit statistics
- export a reusable model object

## 2) How this tab loads

In the main app, Curve Builder is lazily loaded.

Meaning:

- the heavy UI is created when you first open the tab
- initial message indicates the tab will load on first open

This improves startup responsiveness of the full application.

## 3) Main layout

The embedded Curve Builder UI contains:

- Plot region (left)
- Statistics panel (left, below plot)
- Controls panel (right)

The controls panel is organized into card-like sections.

## 4) Load data section

Controls:

- Loaded file display
- Load data button

After loading:

- axis and filter controls are enabled
- column selectors are populated
- plotting actions become available

## 5) Axes section

Controls:

- X-axis column selector
- Y-axis column selector
- Confirm plot button

Use Confirm plot to render selected x/y data before fitting.

## 6) Filter section

Controls:

- Filter column selector
- Exact value to keep text input
- Add button
- Show active filters button

Behavior:

- filters reduce rows used for plotting/fitting
- active filters can be reviewed and managed from popup

Practical tip:

- apply filters before plotting so fit and interval calculations use the exact
  subset you intend.

## 7) Model section

Controls:

- Fit type:
  - polynomial
  - power
  - custom
- Polynomial order
- Custom LaTeX expression
- Confirm function button
- Fit parameters (comma-separated)

### Custom function preview

Confirm function opens a preview dialog that renders:

- the parsed expression
- gradient terms
- higher-order derivatives when needed (for higher-order delta workflows)

Use this to validate custom model syntax before fitting.

## 8) Joint CI/PI methods section

Method choices:

- Exact analytical
- Delta
- Monte Carlo
- Profile likelihood
- Quantile regression

Related controls:

- Delta order: first-order or higher-order
- Error model: gaussian, laplace, logistic, student_t, hyperbolic_secant,
  skew_normal
- Monte Carlo mode: parametric or residual bootstrap
- CI coverage (%)
- PI coverage (%)

Not all controls are active for all methods. Visibility/enablement changes based
on the selected method.

## 9) Actions section

Controls:

- Apply fit
- Export model

### Apply fit

Runs model fitting for current plot data and selected method/options.

Expected outcomes:

- fit curve overlay on plot
- uncertainty overlays where applicable
- updated statistics in the stats panel

### Export model

Exports fitted model object for downstream use (for example inverse estimation).

During export, the UI can prompt for optional provenance metadata.

## 10) Provenance metadata dialog (on export)

When exporting a model, you can enrich metadata fields such as:

- date_of_creation
- smoothing_algorithm
- baseline_algorithm
- peak_finding_method
- fit_method
- error_model

You can also add custom key/value metadata entries.

This is useful for traceability and auditability.

## 11) Method-view navigation

When method-specific diagnostic views are available, navigation controls appear:

- Prev
- Next
- Method view label

Use these to step through method diagnostics tied to the active fit.

## 12) Practical workflows

### Example A: polynomial fit with classic intervals

1. Load calibration table.
2. Select x-axis as concentration and y-axis as response.
3. Confirm plot.
4. Fit type = polynomial, order = 2.
5. Method = Delta, Delta order = first-order.
6. CI coverage = 95, PI coverage = 95.
7. Click Apply fit.
8. Review fit curve, interval overlays, and statistics panel.
9. Export model.

### Example B: custom model with Monte Carlo intervals

1. Load data and plot x/y.
2. Fit type = custom.
3. Enter custom expression, for example a*x/(b + x).
4. Enter fit parameters, for example a,b.
5. Click Confirm function and verify preview/derivatives.
6. Choose Monte Carlo method.
7. Choose mode (parametric or residual bootstrap).
8. Set desired CI/PI coverage.
9. Apply fit and inspect diagnostics.
10. Export model with provenance notes.

## 13) Common issues and fixes

### Confirm plot is disabled

Cause:

- data not loaded or axis selectors not ready.

Fix:

- load data first and ensure valid axis columns are selected.

### Custom model fit fails

Common causes:

- expression parse error
- missing/incorrect parameter names
- poor starting behavior for current data

Fix:

- use Confirm function preview to validate expression and derivatives
- simplify expression and retry
- verify x/y data ranges and filtering

### Export model unavailable

Cause:

- no valid fit has been applied yet.

Fix:

- run Apply fit successfully first.

## 14) Best-practice checklist

Before applying fit:

- plot uses intended filtered rows
- fit type and options match analysis intent
- CI/PI coverage and method are explicitly chosen

Before exporting model:

- inspect fit diagnostics and residual behavior
- verify equation and parameter plausibility
- add provenance metadata for reproducibility

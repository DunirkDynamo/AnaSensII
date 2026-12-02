# Inverse Estimation Tab User Guide

This guide explains the Inverse Estimation tab end to end: every input box,
which run buttons do what, table outputs, and export behavior.

## 1) Purpose of the tab

The tab estimates unknown concentration (or another inverse target) from measured
signal values using a previously saved standard-curve model.

It supports two input workflows:

- Voltammogram-object workflow
- Data-table workflow

And two solver styles:

- Quantile Regression
- Least Squares Regression

## 2) Main layout

The tab contains:

- Input card (paths, metric columns, regression type, run/export buttons)
- Status line
- Loaded data table preview (hidden until table is loaded)
- Inverse-estimated table preview (hidden until table inversion is run)
- Results table for voltammogram-object workflow

## 3) Inputs card: all controls

### Voltammogram folder

Controls:

- read-only path field
- Browse button

Browse expects a folder of voltammogram pickles loadable by the inverse data
loader.

After loading:

- Measurement metric column combo is populated from calibration-table columns
- Run Inverse Estimation may become enabled (if standard curve is loaded)

### Load from table

Controls:

- read-only path field
- Browse button

Supported file types:

- CSV (.csv)
- Excel (.xls, .xlsx)

After loading:

- Loaded data table preview is shown (first 10 rows)
- Table metric column combo is populated from table columns
- Run Table Inversion may become enabled (if standard curve is loaded)

### Table metric column

Used only for the table workflow. Select the numeric measured-signal column to
invert.

### Measurement metric column

Used only for the voltammogram-object workflow. Select which calibration-table
column in loaded objects should be inverted.

### Standard curve file

Controls:

- read-only path field
- Browse button

Expected input:

- Pickle file containing a standard-curve object compatible with the inverse
  service

When loaded:

- A standard-curve preview dialog is opened
- Run buttons are re-evaluated for enablement

### Regression type

Options:

- Quantile Regression
- Least Squares Regression

This choice controls which inverse solver is used for both workflows.

## 4) Action buttons

### Run Inverse Estimation

Applies inverse estimation to loaded voltammogram objects using:

- selected measurement metric column
- loaded standard curve
- selected regression type

Outputs:

- populates the results table with one row per item
- enables Export Results CSV

Results table columns:

- Name
- Measured Value
- Estimate
- Low Limit
- Upper Limit
- Error

### Run Table Inversion

Applies inverse estimation row-by-row to the selected table column.

Behavior:

- non-numeric/NaN measured values produce NaN inverse outputs
- solver errors for individual rows are caught and written as NaN outputs

Appended output columns in modified table:

- Lower Limit
- Estimate
- Upper Limit

After run:

- Inverse-estimated data table preview is shown
- Export Modified Table becomes enabled

### Export Results CSV

Exports voltammogram-workflow results table to CSV.

### Export Modified Table

Exports the modified data table (table workflow) with inverse-estimation columns.

Supported formats:

- CSV (.csv)
- Excel (.xlsx)

## 5) Standard-curve preview dialog

When a standard curve is loaded, a preview dialog opens to help validate model
quality before inversion.

It includes:

- fit plot with fitted curve overlay
- confidence/prediction band overlays when available
- estimation/measurement range guides when available
- residual diagnostics plot when available
- text summary including:
  - model type
  - parameter names/values
  - covariance matrix
  - fit and estimation domains
  - provenance metadata

## 6) Enablement logic

Run buttons are intentionally gated:

- Run Inverse Estimation is enabled only when:
  - at least one voltammogram object is loaded
  - standard curve is loaded
  - measurement metric combo has at least one column

- Run Table Inversion is enabled only when:
  - data table is loaded
  - standard curve is loaded
  - table metric combo has at least one column

## 7) Worked examples

### Example A: voltammogram-object inversion

Goal: estimate concentration from calibration-table signal in objects.

1. Browse Voltammogram folder and load object set.
2. In Measurement metric column, pick metric (for example subcal).
3. Browse Standard curve file and load curve pickle.
4. Choose Regression type (Quantile Regression or Least Squares Regression).
5. Click Run Inverse Estimation.
6. Review Name/Estimate/limits in results table.
7. Click Export Results CSV.

### Example B: table inversion

Goal: add inverse-estimated concentration to a CSV table.

1. Browse Load from table and open CSV/Excel.
2. In Table metric column, select numeric signal column.
3. Load standard curve file.
4. Choose regression type.
5. Click Run Table Inversion.
6. Confirm new columns appear in preview:
   - Lower Limit
   - Estimate
   - Upper Limit
7. Click Export Modified Table and choose CSV or XLSX.

## 8) Common issues and fixes

### Run buttons remain disabled

Check all required inputs are loaded for that workflow:

- voltammogram or table source
- standard curve
- appropriate metric column selection

### Non-numeric Column warning

Cause:

- selected table metric column cannot be parsed as numeric.

Fix:

- choose a numeric column or clean source table values.

### Sparse NaN output rows in table inversion

Possible causes:

- original measured value is missing
- solver failed for that row's value/range

Fix:

- inspect measured values and ensure they are within model-supported range.

### Export Modified Table writes CSV when no extension given

Behavior is expected. If no extension is supplied, CSV is used.

## 9) Practical checklist

Before running:

- standard curve loaded and preview looks reasonable
- correct metric column selected
- regression type matches your method choice

After running:

- check limits are monotonic (Low <= Estimate <= Upper for valid rows)
- review Error column in results workflow
- export immediately to preserve run outputs

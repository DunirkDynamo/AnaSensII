# Calibrator Tab User Guide

This guide explains the **Calibrator** tab in detail: every control box, how
row matching works, how calibration values are computed, and what outputs are
generated.

The Calibrator is designed to compare an analyte signal against a control
signal on a row-by-row basis and produce one calibrated value per analyte row.

## 1) What the tab does

The tab supports two calibration methods:

- `subcal`: analyte minus control
- `divcal`: analyte divided by control

In formula form:

- `subcal = analyte_peak - control_peak`
- `divcal = analyte_peak / control_peak`

The peak value used in these formulas comes from whichever **Peak-height
column** you select.

## 2) Data requirements

### CSV mode

For **CSV data table**, load a single CSV containing extracted parameters. The
table must include:

- one column used to separate analyte vs control rows (selected as **Filter column**)
- one numeric column used as signal (selected as **Peak-height column**)
- any optional columns needed to uniquely match analyte rows to control rows

### Measurement-object mode

For **Measurement objects (pickles)**, select a parent folder with this layout:

```text
parent_folder/
  measurement_name/
    Full Measurement Info/
      measurement_info.pkl
```

Each `measurement_info.pkl` must contain an `extracted_parameters` DataFrame.

## 3) UI walkthrough: every card and box

The left panel is a sequence of cards. Configure them top to bottom.

### Data source card

- **Data source** combo:
  - `CSV data table`
  - `Measurement objects (pickles)`
- **Load data** button:
  - CSV mode opens a file picker for `.csv`
  - pickle mode opens a directory picker
- **Status text**:
  - shows the loaded filename or number of measurement objects

What this card controls:

- which backend loader is used
- whether **Finalize && Save to Pickles** can be used later

### Calibration method card

- **Calibration method** combo:
  - `subcal (subtraction)`
  - `divcal (division)`

What this card controls:

- the output result column name (`subcal` or `divcal`)
- the arithmetic applied to each matched analyte/control pair

### Grouping card

This card defines analyte/control identity and the signal column.

- **Filter column**:
  - the column whose value defines to which peak group a particular peak belongs (for example `Label`, `Condition`,
    `SampleType`)
- **Analyte**:
  - one value from Filter column (for example `Target`)
- **Control**:
  - one value from Filter column (for example `Calibrant`)
- **Peak-height column**:
  - numeric column used in calibration formulas
  - defaults to `peak_heights` when present and numeric

Important behavior:

- the selected **Filter column** is not allowed as a match filter (to avoid
  conflicting logic)
- the selected **Peak-height column** is also excluded from match filters

### Peak tagging card

Use this only when peaks are not already grouped/tagged in your data.

- **Peak-location column**:
  - numeric position column (often `peak_potentials`)
- **Set Peak Tags**:
  - opens a rule dialog where you define named location windows
- **Status text**:
  - shows configured peak-tag rules
- Note under the button:
  - `*Only needed if peaks are not pre-tagged`

What peak tagging writes:

- a `peak_group` column, assigned by location-window rules

### Match filters (optional) card

This card controls row-to-row pairing quality.

- **Filter dropdown** + **Add filter**:
  - adds a column to the active match set
- active filters appear as checkbox chips:
  - uncheck a chip to remove that filter
- **Clear all filters**:
  - removes every active match filter

How filters are applied:

- for each analyte row, candidate control rows are filtered by exact equality
  on all selected match-filter columns

### Action buttons

- **Run Calibration**:
  - validates selections
  - computes calibration output
  - refreshes preview table
  - enables Peak density controls
- **Finalize && Save to Pickles**:
  - enabled only in measurement-object mode after a successful calibration
  - writes `calibration_table` back into each source pickle
- **Export Result to CSV**:
  - exports the current preview table to CSV

### Peak density card

Available after calibration succeeds.

- **Numeric column**:
  - any fully numeric result column
- **Group by filter**:
  - choose grouping column for multi-group plotting, or
  - `All rows (no grouping)` for one combined pair of plots
- **View Peak Density**:
  - opens the density dialog

## 4) Matching logic in plain language

For each analyte row:

1. Start with all rows labeled as control.
2. Apply each match filter as exact equality.
3. If exactly one control row remains, compute calibration.
4. If zero or multiple control rows remain, calibration for that analyte row is `NaN`.

This design prevents ambiguous calibration when matching is not unique.

### Example: why match filters matter

Suppose your Filter column is `Label`, analyte is `Sample`, control is
`Control`, and you have two runs:

| Label   | Run | Electrode | peak_heights |
|---------|-----|-----------|--------------|
| Sample  | A   | E1        | 12.5         |
| Control | A   | E1        | 10.0         |
| Control | A   | E2        | 9.8          |

If you match only on `Run`, the analyte row `(A, E1)` sees two controls in run
`A`, so match is non-unique and output is `NaN`.

If you match on both `Run` and `Electrode`, the analyte row matches exactly one
control row, and calibration can be computed.

## 5) Output table structure

The output is a **wide table** with one row per analyte row.

### Column pattern

- match-filter columns appear once (unsuffixed)
- all other source columns are duplicated:
  - `<column>_analyte`
  - `<column>_calibrant`
- method result appears once as `subcal` or `divcal`
- `Analyte` and `Calibrant` text columns identify selected labels

This preserves all original context while keeping analyte vs calibrant values
explicit.

### Example output snippet

If source columns are `Label`, `Run`, `peak_heights`, `peak_potentials`, and
match filter is `Run`, output can look like:

| Run | Analyte | Calibrant | Label_analyte | Label_calibrant | peak_heights_analyte | peak_heights_calibrant | peak_potentials_analyte | peak_potentials_calibrant | subcal |
|-----|---------|-----------|---------------|-----------------|----------------------|------------------------|-------------------------|---------------------------|--------|
| A   | Sample  | Control   | Sample        | Control         | 12.5                 | 10.0                   | -0.21                   | -0.22                     | 2.5    |

## 6) Peak density dialog details

The **View Peak Density** dialog shows one section per group (or one section for
all rows).

Each section contains two plots:

- left: histogram + KDE + mean/median lines
- right: cumulative histogram + normal CDF reference

Each section also contains:

- stats row above plots:
  - `n`, `mean`, `median`, `std`, `skew`, `kurtosis`
- legend row below plots describing each curve/line

The popup is vertically scrollable when multiple groups are shown.

### Exporting density plots

Use **Export PNG** in the dialog.

- if filename has no extension, `.png` is added automatically
- export includes all group sections in one stacked image

## 7) End-to-end workflow examples

### Example A: standard CSV calibration

1. Data source: `CSV data table`, then **Load data**.
2. Calibration method: `subcal`.
3. Grouping:
   - Filter column: `Label`
   - Analyte: `ABsTCA`
   - Control: `Control`
   - Peak-height column: `peak_heights`
4. Match filters:
   - add `Measurement`
   - add `peak_group`
5. Click **Run Calibration**.
6. Verify preview columns include:
   - `subcal`
   - `peak_heights_analyte`
   - `peak_heights_calibrant`
7. Export with **Export Result to CSV**.

### Example B: measurement-object batch calibration

1. Data source: `Measurement objects (pickles)`, then **Load data**.
2. Set Grouping and Match filters as above.
3. Run calibration.
4. Review stacked preview across measurements.
5. Click **Finalize && Save to Pickles** to write each measurement's
   `calibration_table` back into its source pickle.

## 8) Common warnings and how to fix them

### "Select a filter column first"

Choose a **Filter column** in Grouping before running.

### "Select a peak-height column first"

Pick a numeric **Peak-height column**.

### "All control values are NaN"

Usually means non-unique or missing control matches. Add or adjust match
filters so each analyte row maps to exactly one control row.

### `divcal` contains `NaN`

In division mode, `control = 0` yields `NaN` by design. Check control signal
quality and preprocessing.

### Peak density says not enough data

At least two numeric values are required per plotted group.

## 9) Practical filter-selection strategy

To improve pairing reliability, prefer match columns that together identify a
single physical comparison unit, such as:

- measurement name or file/run ID
- electrode identifier
- curve index / sweep index
- peak group (if multiple peaks per run)

Avoid weak filters like day-only or batch-only if they leave many candidate
control rows.

## 10) Summary checklist

Before clicking **Run Calibration**, confirm:

- data is loaded
- Filter column, Analyte, and Control are correct
- Peak-height column points to the intended numeric signal
- match filters are sufficient for unique pairing
- method (`subcal` or `divcal`) matches your analysis intent

After running, confirm:

- expected row count
- expected result column (`subcal` or `divcal`)
- low `NaN` rate in calibrant/result columns
- export saved successfully

# Explore Tab User Guide

This guide explains the Explore tab in depth. It covers each box, table,
filter mode, plot type, fit workflow, and export path.

## 1) Purpose of the Explore tab

The Explore tab is for fast visual exploration of tabular data and optional
model overlays on scatter plots.

It supports:

- loading CSV/Excel tables
- creating a derived table by keeping selected columns
- filtering both derived tables and plotting datasets
- multiple plot types (scatter, histogram, boxplot, pairplot, hexbin)
- scatter overlays (contours, fits)
- fit management and export of fit statistics
- plot formatting controls (title, axes labels, axis limits)

## 2) Main layout

The tab is split into:

- Left controls panel (scrollable): load, filter, plot configuration, actions
- Right content panel: plot preview, Plot Format button, table previews, log

## 3) Section 1: Load data table

Controls:

- Load CSV / Excel
- status label
- Create New Table
- Row filter for new table controls

Supported file types:

- CSV (.csv)
- Excel (.xls, .xlsx)

When a table loads:

- plotting selectors are populated
- plot controls are enabled
- preview table shows first 10 rows
- previous fit/overlay state is reset

## 4) Create New Table workflow

This workflow creates a derived table you can plot separately.

### 4.1 Keep Columns dialog

Triggered by Create New Table.

Controls:

- checkbox list of all columns
- Select all / Unselect all
- Confirm

Behavior:

- requires at least one selected column
- builds a derived base table from selected columns
- enables row filtering for the new table

### 4.2 Row filter for new table

Controls:

- Column
- Filter type: equal to, greater than, less than
- Value
- Confirm Filter
- Show all filters

Filter semantics:

- equal to: supports comma-separated values
- greater than / less than: numeric only
- multiple filters are applied sequentially in the order added

Active filters popup:

- table view of all filters
- Select all / Unselect all / Delete selected
- deleting filters recalculates the derived table immediately

## 5) Section 2: Choose plot type

Controls:

- Dataset selector: Original data or Filtered data
- Plot type selector:
  - Scatterplot
  - Histogram
  - Boxplot
  - Pairplot
  - Hexbin

Dataset selector appears only after a derived table exists.

## 6) Plot-time filtering (applies before plotting)

Controls:

- Filter column
- Filter type: (none), equal to, greater than, less than, between
- Value
- Second value (shown only for between)

Rules:

- equal to supports comma-separated values and matches text and numeric forms
- greater than / less than / between require numeric columns
- for between, bounds are sorted automatically (low/high order does not matter)

Example:

- Column = concentration
- Filter type = between
- Lower value = 0.5
- Second value = 2.0

Result: only rows with concentration in [0.5, 2.0] are plotted.

## 7) Plot-type specific controls

### 7.1 Scatterplot controls

- X column
- Y column
- Hue/category (optional)
- Fit model:
  - Polynomial
  - Power
  - Constant / Average
  - Custom
- Polynomial order
- Custom expression
- Custom parameters (comma-separated)
- Select hues to fit

Scatter actions available after plot generation:

- Add contours (2D Gaussian ellipse overlays)
- Add fit (one or many, depending on hue selection)
- Manage fits

### 7.2 Histogram controls

- Value column

### 7.3 Boxplot controls

- Category/hue column
- Value column

Extra tool:

- Show stats / summary button (enabled after a boxplot is generated)

### 7.4 Pairplot controls

- Multi-select list of columns
- Ctrl/Cmd-click or Shift-click for multiple selection

### 7.5 Hexbin controls

- X column
- Y column

## 8) Plot actions and what they do

### Generate plot

Renders currently selected plot type using current dataset and plot-time filter.

### New/Clear

Resets plot area and related selections/overlays to defaults.

### Add contours (scatter only)

Adds Gaussian contour ellipses over scatter data.

### Add fit (scatter only)

Fits the selected model to scatter data.

Behavior:

- no hue: one fit over all displayed points
- with hue: one fit per selected hue group
- each fit gets a separate color and legend entry

### Manage fits (scatter only)

Opens a popup listing fit overlays.

Controls:

- Select all
- Unselect all
- Delete selected

Deleting overlays updates legend and fit-export content.

### Export plot image

Exports rendered plot to image/vector formats:

- PNG, JPEG, PDF, SVG

### Export data

Exports two separate files when fits exist:

- baseName_data.csv or .xlsx
- baseName_stats.csv or .xlsx

If no fits exist, only the data file is created.

Stats file includes fit metadata such as model name, equation, parameters,
residual std, dof, and hue tags.

### Export New Table

Exports the derived table (filtered/kept-column table) to CSV or Excel.

## 9) Plot Format popup

Open via Plot Format button under the plot.

Editable fields:

- Plot title
- X-axis title
- Y-axis title
- X min / X max
- Y min / Y max

Buttons:

- Apply: validates and applies title/label/limit overrides
- Reset: clears overrides and restores automatic defaults
- Close

Validation:

- axis limits must be numeric or blank
- min must be less than max if both are provided

## 10) Right-panel tables and log

### Loaded data preview

- shows first 10 rows of loaded original table

### New table preview

- shows first 10 rows of derived table when available

### Log panel

- records actions, warnings, and export paths

## 11) Worked examples

### Example A: filtered scatter with hue-specific polynomial fits

Goal: compare trend lines by category while ignoring low-quality rows.

1. Load a table.
2. Plot type: Scatterplot.
3. Set X and Y columns.
4. Set Hue/category to a grouping column.
5. Set plot filter:
   - column: quality_score
   - type: greater than
   - value: 0.8
6. Generate plot.
7. Click Select hues to fit and choose desired categories.
8. Fit model: Polynomial, order 2.
9. Click Add fit.
10. Use Manage fits to remove any unwanted overlays.
11. Export data to produce both data and stats files.

### Example B: create a compact derived table then plot boxplot

Goal: reduce a wide source table before plotting distribution by group.

1. Click Create New Table.
2. In Keep Columns, keep only:
   - sample_id
   - group
   - response
3. Confirm.
4. In Row filter for new table:
   - column: group
   - type: equal to
   - value: control, treated
5. Confirm Filter.
6. Dataset: Filtered data.
7. Plot type: Boxplot.
8. Category/hue column: group.
9. Value column: response.
10. Generate plot.
11. Click Show stats / summary to inspect distribution details.

## 12) Common issues and fixes

### Plot filter numeric error

Cause:

- using greater than / less than / between on a non-numeric column.

Fix:

- switch to equal to for categorical columns, or choose a numeric column.

### Fit fails or fits are skipped for some hues

Cause:

- too few points in one or more hue subsets.

Fix:

- reduce filtering, combine categories, or fit only groups with enough points.

### Export data only writes one file

Cause:

- no fit overlays at export time.

Fix:

- add one or more fits first if stats export is required.

## 13) Practical checklist

Before generating a plot:

- correct dataset selected (original vs filtered)
- plot-time filter values valid
- required columns selected for chosen plot type

Before exporting:

- plot is generated
- expected overlays are present
- for stats export, fits are present

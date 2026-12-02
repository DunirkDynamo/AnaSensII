# Pipeline Tab User Guide

This guide explains the Pipeline tab in practical detail: what each control does,
which settings are sent to the backend runner, and how to run single or batch
analysis safely.

## 1) Purpose of the Pipeline tab

The Pipeline tab is the launch surface for the native analysis workflow. It
collects your configuration and sends one run request to the backend process.

At a high level:

1. Select input path and source type.
2. Choose single vs batch processing.
3. Configure preprocessing (manually or from JSON).
4. Configure optional peak tagging.
5. Choose which visualization outputs to render.
6. Click Run Full Pipeline.

## 2) Main layout

The tab has three core areas:

- Input and processing configuration card (left side of top row)
- Visualization options card (right side of top row)
- Action and runtime area (Run/Clear, status text, log panel)

## 3) Input and processing card

### Input path

Controls:

- Input path text field
- Browse button

How Browse behaves:

- Source = Legacy CSV: opens folder picker
- Source = JSON and mode = Single: opens JSON file picker
- Source = PSSession and mode = Single: opens .pssession file picker
- Any source with mode = Batch: opens folder picker

Why this matters:

- The backend expects either one file (single mode) or a folder of files/folders
  (batch mode), depending on source and mode.

### Input source

Options:

- Legacy CSV
- Converted JSON
- Direct pssession

This changes both the placeholder hint and the file/folder picker behavior.

### Analysis mode

Options:

- Single measurement
- Batch analysis

Use Single for one measurement payload. Use Batch when processing many
measurements in one run.

## 4) Preprocessing parameters

You can configure preprocessing in two ways:

- Configure Preprocessing... (interactive dialog)
- Load From JSON... (import settings from file)

A summary line below the buttons always shows the active preprocessing values.

### 4.1 Configure Preprocessing dialog

The dialog includes:

- Cut data: points from beginning
- Cut data: points from end
- Cut post-preprocess: points from beginning
- Cut post-preprocess: points from end
- Savgol smoothing: window length
- Savgol smoothing: polyorder
- Baseline subtraction method
- Method-specific baseline settings

Baseline methods:

- pybaselines - snip
- pybaselines - rolling_ball
- Ekidna moving average

Method-specific controls are enabled only when relevant.

Validation rules applied when saving:

- Savgol window length is forced odd
- Savgol polyorder is forced to be less than window length

### 4.2 Load preprocessing from JSON

The loader accepts multiple key aliases for compatibility with older files.

Examples of accepted key families:

- cut_start_points, cut_start, cut_beginning_points
- smooth_window_length, savgol_window_length, window_length
- baseline_algo, baseline_algorithm, baseline_method

Special mapping:

- baseline algorithm value mor is interpreted as rolling_ball

This compatibility layer makes it safer to reuse older presets without editing
JSON manually.

## 5) Peak tagging section

Controls:

- Enable peak tagging (checkbox)
- Set Peak Tags (button)
- Peak-tag summary text

When disabled:

- Peak-tag controls are hidden from run payload

When enabled:

- Set Peak Tags opens a dialog to define named peak windows

### Peak-tag dialog controls

- Add Peak
- Load From JSON...
- Select All
- Unselect All
- Delete Selected
- One editable row per peak window:
  - Peak Name
  - Min Peak Location
  - Max Peak Location

Validation:

- max location must be greater than or equal to min location

JSON import accepts windows under keys such as:

- windows
- peak_groups
- peak_tags

## 6) Visualization options card

These checkboxes control which diagnostic figures are requested:

- 2D peak-coordinate drift
- 1D peak-coordinate drift
- Overlay tagged sweeps
- Preprocessing overview (raw / smoothed / baseline)

All are enabled by default.

## 7) Run and runtime area

### Run Full Pipeline

- Emits the complete current settings as a run request to the main app shell.
- The shell launches the backend in a separate process.

### Clear

Resets the tab state to defaults, including:

- input/source/mode
- preprocessing settings
- peak-tag settings
- visualization toggles
- status text and log output

### Status and log

- Status line shows high-level state (Ready, Running, selected path messages)
- Log panel streams backend output and progress messages

## 8) End-to-end examples

### Example A: single converted JSON file

Goal: run one converted JSON measurement with custom smoothing.

1. Input source: Converted JSON.
2. Analysis mode: Single measurement.
3. Browse and choose one .json file.
4. Open Configure Preprocessing....
5. Set Savgol window length = 21 and polyorder = 3.
6. Keep baseline method = snip.
7. Optional: disable 2D drift if not needed.
8. Click Run Full Pipeline.

Expected behavior:

- Status switches to Running.
- Log starts receiving backend messages.
- Run button is disabled during execution.

### Example B: batch pssession folder with peak tagging

Goal: process many .pssession files with explicit peak-group windows.

1. Input source: Direct pssession.
2. Analysis mode: Batch analysis.
3. Browse and choose folder containing .pssession files.
4. Enable peak tagging.
5. Click Set Peak Tags and add windows, for example:
   - MB_low: min -0.32, max -0.26
   - MB_high: min -0.12, max -0.06
6. Keep visualization options enabled.
7. Click Run Full Pipeline.

Expected behavior:

- Peak-tag summary shows configured groups.
- Run request includes peak-tagging enabled and all windows.

## 9) Common issues and fixes

### Run does nothing useful / backend immediately fails

Check:

- Input path points to correct file/folder for selected source and mode.
- File extension matches source type in single mode.

### Imported JSON does not change all expected fields

Possible cause:

- JSON keys do not map to known aliases.

Fix:

- Use keys shown in this guide under JSON compatibility.
- Or open Configure Preprocessing... and set values explicitly.

### Peak tagging enabled but no groups listed

Possible cause:

- Peak tagging checkbox is on, but no windows were saved.

Fix:

- Reopen Set Peak Tags and define at least one named window.

## 10) Quick checklist before clicking Run

- Correct input source selected
- Correct single vs batch mode selected
- Input path valid
- Preprocessing summary matches intent
- Peak tagging configured (if enabled)
- Visualization toggles set as desired

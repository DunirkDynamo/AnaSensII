"""Core calibration logic (pure computation, no UI concerns).

This module provides calibrators that operate on extracted-parameter tables and
measurement object collections. It intentionally avoids GUI and filesystem code
so it can be tested and reused independently.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from anasens.calibrator.models import (
    BatchCalibrationResult,
    CalibrationMethod,
    CalibrationRequest,
    CalibrationResult,
    MeasurementObject,
)


class DataTableCalibrator:
    """Calibrate a single extracted-parameters DataFrame.

    Matches each analyte row to exactly one control row using a caller-selected grouping column
    and any caller-specified match-filter columns, then applies the requested
    arithmetic calibration method to the peak_heights column.
    """

    def calibrate(self, dataframe: pd.DataFrame, request: CalibrationRequest) -> CalibrationResult:
        """Pair analyte and control rows and compute calibration values.

        Args:
            dataframe: Extracted-parameters table containing at least the grouping column and the selected
                peak-height column.
            request: Fully specified calibration request.

        Returns:
            CalibrationResult with a result table containing one row per matched pair.

        Raises:
            ValueError: If required columns are absent or labels are not found.

        Example:
            >>> request = CalibrationRequest(
            ...     group_column="Condition",
            ...     analyte_label="Analyte",
            ...     control_label="Control",
            ...     method="subcal",
                    ...     peak_height_column="peak_heights",
                    ...     match_filters=["CurveIndex"],
            ... )
            >>> result = DataTableCalibrator().calibrate(df, request)
            >>> "subcal" in result.result_table.columns
            True
        """
        self._validate(dataframe, request)

        # Select analyte and control rows based on the chosen grouping column.
        analyte_rows = dataframe[dataframe[request.group_column] == request.analyte_label]
        control_rows = dataframe[dataframe[request.group_column] == request.control_label]

        # Build one output record per analyte row after best-effort matching.
        source_columns = dataframe.columns.tolist()
        records: list[dict] = []
        for _, analyte_row in analyte_rows.iterrows():
            # Start with all control rows, then constrain by requested match filters.
            match_mask = pd.Series([True] * len(control_rows), index=control_rows.index)
            for column in request.match_filters:
                match_mask &= control_rows[column] == analyte_row[column]

            matched = control_rows[match_mask]
            if len(matched) != 1:
                # Non-unique or missing match cannot be calibrated deterministically.
                calibrated_value = np.nan
                control_row = None
            else:
                control_row = matched.iloc[0]
                control_height = float(control_row[request.peak_height_column])
                analyte_height = float(analyte_row[request.peak_height_column])
                calibrated_value = self._apply_method(analyte_height, control_height, request.method)

            record: dict = {
                "Analyte": request.analyte_label,
                "Calibrant": request.control_label,
                request.method: calibrated_value,
            }

            for column in request.match_filters:
                record[column] = analyte_row[column]

            for column in source_columns:
                if column in request.match_filters:
                    continue
                record[f"{column}_analyte"] = analyte_row[column]
                record[f"{column}_calibrant"] = np.nan if control_row is None else control_row[column]

            records.append(record)

        result_table = pd.DataFrame(records)
        result_table = self._order_columns(result_table, request, source_columns)

        return CalibrationResult(
            result_table=result_table,
            method=request.method,
            analyte_label=request.analyte_label,
            control_label=request.control_label,
            source_mode="data_table",
        )

    def _validate(self, dataframe: pd.DataFrame, request: CalibrationRequest) -> None:
        """Validate calibration input table and request semantics.

        Args:
            dataframe: Candidate extracted-parameter table.
            request: User-selected calibration request.

        Raises:
            ValueError: If required columns or values are missing.
        """
        required = {request.group_column, request.peak_height_column}
        missing = required - set(dataframe.columns)
        if missing:
            raise ValueError(f"DataFrame is missing required columns: {missing}")
        if request.analyte_label not in dataframe[request.group_column].values:
            raise ValueError(
                f"Analyte value '{request.analyte_label}' not found in column '{request.group_column}'."
            )
        if request.control_label not in dataframe[request.group_column].values:
            raise ValueError(
                f"Control value '{request.control_label}' not found in column '{request.group_column}'."
            )
        for column in request.match_filters:
            if column not in dataframe.columns:
                raise ValueError(f"Match filter column '{column}' not found in DataFrame.")

    def _apply_method(self, analyte: float, control: float, method: CalibrationMethod) -> float:
        """Apply calibration arithmetic method to one analyte/control pair."""
        if method == "subcal":
            return analyte - control
        if method == "divcal":
            return analyte / control if control != 0 else np.nan
        raise ValueError(f"Unsupported calibration method: {method}")

    def _order_columns(
        self,
        table: pd.DataFrame,
        request: CalibrationRequest,
        source_columns: list[str],
    ) -> pd.DataFrame:
        """Order output columns for readability and downstream consistency."""
        preferred_order: list[str] = [
            *[column for column in request.match_filters if column in table.columns],
            "Analyte",
            "Calibrant",
        ]

        for column in source_columns:
            if column in request.match_filters:
                continue
            preferred_order.append(f"{column}_analyte")
            preferred_order.append(f"{column}_calibrant")

        preferred_order.append(request.method)

        ordered = [col for col in preferred_order if col in table.columns]
        remaining = [col for col in table.columns if col not in ordered]
        return table[ordered + remaining]


class MeasurementObjectCalibrator:
    """Calibrate a collection of MeasurementObject instances.

    Each measurement is calibrated independently using its own extracted_parameters
    table. Results are also stacked into a single pooled output table.
    """

    def __init__(self) -> None:
        self._single_calibrator = DataTableCalibrator()

    def calibrate(
        self,
        measurements: list[MeasurementObject],
        request: CalibrationRequest,
    ) -> BatchCalibrationResult:
        """Calibrate each measurement and return a combined result.

        Args:
            measurements: List of loaded measurement objects.
            request: Fully specified calibration request.

        Returns:
            BatchCalibrationResult with per-measurement tables and a stacked result.

        Raises:
            ValueError: If no measurements could be calibrated.
        """
        # Accumulate per-measurement and pooled calibration outputs.
        per_measurement: dict[str, pd.DataFrame] = {}
        stacked_rows: list[pd.DataFrame] = []

        for measurement in measurements:
            try:
                # Reuse single-table calibrator for each measurement payload.
                result = self._single_calibrator.calibrate(measurement.extracted_parameters, request)
                table = result.result_table.copy()
                table.insert(0, "Measurement", measurement.measurement_name)
                measurement.calibration_table = table
                per_measurement[measurement.measurement_name] = table
                stacked_rows.append(table)
            except ValueError:
                continue

        if not stacked_rows:
            raise ValueError("No measurements could be calibrated with the provided request.")

        stacked_table = pd.concat(stacked_rows, ignore_index=True)
        stacked_result = CalibrationResult(
            result_table=stacked_table,
            method=request.method,
            analyte_label=request.analyte_label,
            control_label=request.control_label,
            source_mode="measurement_objects",
        )

        return BatchCalibrationResult(
            stacked_result=stacked_result,
            per_measurement_tables=per_measurement,
        )

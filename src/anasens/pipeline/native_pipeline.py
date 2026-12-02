"""Native object-oriented analysis pipeline implementation.

This module orchestrates the end-to-end workflow:
1. Load normalized measurements.
2. Preprocess each sweep.
3. Extract peak parameters.
4. Persist tables/artifacts.
5. Render selected visualizations.

The analysis math is implemented in dedicated feature/preprocess modules;
this class coordinates those stages and manages I/O boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Iterable

import numpy as np
import pandas as pd

from anasens.config import PeakTagWindowConfig, PipelineConfig
from anasens.domain import Measurement, MeasurementSummary, SweepData
from anasens.features.integration import integrate_simpson
from anasens.features.peaks import find_peaks_with_widths
from anasens.features.tables import build_analyte_data_table
from anasens.io.measurement_loader import MeasurementLoader
from anasens.io.measurement_store import save_pickle
from anasens.preprocess.baseline import baseline_subtraction
from anasens.preprocess.cutoff import cut_points
from anasens.preprocess.smoothing import smooth_voltammogram
from anasens.visualization.pipeline_visualizations import (
    render_1d_peak_drift,
    render_2d_peak_drift,
    render_overlay_scans,
    render_pairplot,
    render_peak_coordinate_density,
    render_preprocessing_overview,
)


@dataclass(slots=True)
class NativeAnalysisPipeline:
    """Run the end-to-end native analysis workflow on typed measurements."""

    measurement_loader: MeasurementLoader = field(default_factory=MeasurementLoader)

    def run_from_config(self, config: PipelineConfig) -> list[MeasurementSummary]:
        """Run the full workflow starting from runtime configuration.

        Args:
            config: Runtime configuration including source/mode/preprocess flags.

        Returns:
            list[MeasurementSummary]: Lightweight processed measurement records.
        """
        measurements = self.measurement_loader.iter_measurements(
            config.input_path,
            config.analysis_mode,
            config.input_source,
        )
        return self.run_measurements(measurements, config)

    def run_measurements(
        self,
        measurements: Iterable[Measurement],
        config: PipelineConfig,
        retain_summary_tables: bool = False,
    ) -> list[MeasurementSummary]:
        """Execute full analysis for all supplied measurements.

        The method intentionally groups work into four stages for each
        measurement:

        1. Resolve/create output folders.
        2. Preprocess and extract each sweep.
        3. Persist tabular and pickle artifacts.
        4. Render selected visualization products.

        Args:
            measurements: Iterable stream of measurement objects.
            config: Runtime execution configuration.
            retain_summary_tables: When ``True``, attach extracted parameter
                tables to returned summaries. Keep ``False`` for lower-memory
                batch runs.

        Returns:
            list[MeasurementSummary]: Lightweight processed measurement records.
        """
        # Retain only lightweight measurement summaries so batch mode can emit
        # run-level metadata without keeping full sweep objects.
        completed_measurements: list[MeasurementSummary] = []
        initialized_extracted_dirs: set[Path] = set()
        visualization_dirs_by_extracted_dir: dict[Path, Path] = {}
        batch_pooled_initialized = False
        (
            total_measurements,
            measurement_position_by_source,
            sweep_total_by_source,
        ) = self._build_progress_context(config)
        is_session_input = config.input_source in ("json", "pssession")

        for measurement_counter, measurement in enumerate(measurements, start=1):

            # Output folder layout: JSON/pssession now uses one shared master
            # folder per source file; legacy CSV keeps compatibility behavior.
            master_root = self._resolve_measurement_output_root(config, measurement)
            analysis_dir = master_root / "Analysis"
            processed_dir = analysis_dir / "Processed Voltammograms"
            extracted_dir = analysis_dir / "Extracted Peak Parameters"
            sweep_info_dir = analysis_dir / "Sweep Info"
            voltammogram_list_pickle_dir = analysis_dir / "Pickled Voltammogram Info List"
            measurement_pickle_dir = analysis_dir / "Full Measurement Info"
            visualization_dir = analysis_dir / "Data Visualization"

            processed_dir.mkdir(parents=True, exist_ok=True)
            extracted_dir.mkdir(parents=True, exist_ok=True)
            sweep_info_dir.mkdir(parents=True, exist_ok=True)
            voltammogram_list_pickle_dir.mkdir(parents=True, exist_ok=True)
            measurement_pickle_dir.mkdir(parents=True, exist_ok=True)
            visualization_dir.mkdir(parents=True, exist_ok=True)
            visualization_dirs_by_extracted_dir.setdefault(extracted_dir, visualization_dir)

            # Filenames are tagged so all artifacts can coexist safely inside
            # shared folders without collisions across measurement/curve pairs.
            measurement_index = int(
                measurement.sweeps[0].qualifiers.get("sweep", 1)
            ) - 1 if measurement.sweeps else 0
            total_sweeps = len(measurement.sweeps)

            if is_session_input and measurement.sweeps:
                source_stem = str(
                    measurement.sweeps[0].qualifiers.get(
                        "SourceStem",
                        measurement.measurement_name.split("__", 1)[0],
                    )
                )
                measurement_position = measurement_position_by_source.get(source_stem, 1)
                sweep_index = int(measurement.sweeps[0].qualifiers.get("sweep", measurement_counter))
                sweep_total = sweep_total_by_source.get(source_stem, max(1, sweep_index))
                print(
                    "[PROGRESS] "
                    f"Analyzing measurement {measurement_position}/{total_measurements} "
                    f"sweep {sweep_index}/{sweep_total}: {measurement.measurement_name}",
                    flush=True,
                )

            # Sweep stage: preprocess -> extract -> persist sweep-level outputs.
            for sweep_counter, sweep in enumerate(measurement.sweeps, start=1):
                if not is_session_input:
                    print(
                        "[PROGRESS] "
                        f"Analyzing measurement {measurement_counter}/{total_measurements} "
                        f"sweep {sweep_counter}/{total_sweeps}: {measurement.measurement_name}",
                        flush=True,
                    )
                self._preprocess_sweep(sweep, config)
                self._extract_sweep_parameters(sweep, config)
                curve_index = int(sweep.qualifiers.get("CurveIndex", 0))
                self._save_sweep_info_pickle(sweep_info_dir, sweep, measurement_index, curve_index)

                # Persist one wide processed voltammogram table per sweep where
                # each curve index contributes a suffixed signal column block.
                self._save_processed_sweep_table(processed_dir, measurement, measurement_index)

            # Measurement stage: build one extracted parameter table and save it.
            extracted_table = self._build_measurement_table(measurement)
            measurement.extracted_parameters = extracted_table
            self._append_pooled_extracted_table(
                extracted_dir,
                extracted_table,
                initialized_extracted_dirs,
            )

            if config.analysis_mode == "batch":
                batch_pooled_initialized = self._append_batch_pooled_table(
                    config,
                    measurement.measurement_name,
                    extracted_table,
                    batch_pooled_initialized,
                )

            completed_measurements.append(
                MeasurementSummary(
                    measurement_name=measurement.measurement_name,
                    extracted_parameters=extracted_table if retain_summary_tables else None,
                )
            )

            # Persist pickled intermediate objects used by legacy downstream tools.
            save_pickle(
                measurement.sweeps,
                voltammogram_list_pickle_dir / f"{measurement_index}_voltammogram_info_list.pkl",
            )
            save_pickle(
                {
                    "voltammogram_list": measurement.sweeps,
                    "extracted_parameters": extracted_table,
                },
                measurement_pickle_dir / f"{measurement_index}_measurement_info.pkl",
            )

            # Visualization stage: each renderer writes filename-tagged outputs.
            self._render_selected_visualizations(
                measurement,
                extracted_table,
                visualization_dir,
                config,
                measurement_index,
                render_drift=False,
            )

        self._render_pooled_drift_visualizations(config, visualization_dirs_by_extracted_dir)

        print("[PROGRESS] Analysis complete.", flush=True)
        return completed_measurements

    def _build_progress_context(
        self,
        config: PipelineConfig,
    ) -> tuple[int, dict[str, int], dict[str, int]]:
        """Build file/sweep progress context for logging.

        Notes:
            For session inputs (json/pssession), one file is treated as one
            measurement and each payload measurement entry is treated as one
            sweep for progress messaging.
        """
        if config.input_source not in ("json", "pssession"):
            return self._legacy_measurement_count_for_logging(config), {}, {}

        files: list[Path]
        if config.analysis_mode == "batch":
            suffixes = (".json",) if config.input_source == "json" else (".pssession",)
            try:
                files = self.measurement_loader.session_loader._resolve_batch_files(
                    config.input_path,
                    suffixes,
                )
            except Exception:
                files = []
        else:
            files = [config.input_path]

        if not files:
            return 1, {}, {}

        source_order: dict[str, int] = {}
        sweep_totals: dict[str, int] = {}

        for index, source_file in enumerate(files, start=1):
            source_stem = self.measurement_loader.session_loader._source_stem_for_path(source_file)
            source_order[source_stem] = index

            try:
                if config.input_source == "json":
                    payload = self.measurement_loader.session_loader._load_single_json_payload(source_file)
                else:
                    payload = self.measurement_loader.session_loader._parse_single_pssession_payload(source_file)
                raw_measurements = payload.get("measurements", []) if isinstance(payload, dict) else []
                sweep_count = len([row for row in raw_measurements if isinstance(row, dict)])
            except Exception:
                sweep_count = 0

            sweep_totals[source_stem] = max(1, sweep_count)

        return max(1, len(files)), source_order, sweep_totals

    def _legacy_measurement_count_for_logging(self, config: PipelineConfig) -> int:
        """Return the measurement denominator for legacy CSV logging."""
        if config.analysis_mode != "batch":
            return 1

        if config.input_source == "legacy_csv":
            if not config.input_path.exists() or not config.input_path.is_dir():
                return 1
            return max(1, len([path for path in config.input_path.iterdir() if path.is_dir()]))

        return 1

    def _resolve_measurement_output_root(self, config: PipelineConfig, measurement: Measurement) -> Path:
        """Resolve the filesystem root where analysis artifacts are written.

        The folder strategy is source-aware:

        1. ``json``/``pssession``: return a shared master folder (one per
           input source stem) so all measurement artifacts land under one
           ``Analysis`` tree.
        2. Legacy CSV single mode: keep historical behavior and write directly
           in the selected input folder.
        3. Legacy CSV batch mode: keep one subfolder per measurement.

        :param config: Runtime pipeline configuration.
        :type config: PipelineConfig
        :param measurement: Measurement currently being processed.
        :type measurement: Measurement
        :return: Output root path used by downstream persistence stages.
        :rtype: Path
        """
        def source_stem_for_measurement() -> str:
            if measurement.sweeps:
                source_stem = measurement.sweeps[0].qualifiers.get("SourceStem")
                if isinstance(source_stem, str) and source_stem.strip():
                    return source_stem.strip()

            return measurement.measurement_name.split("__", 1)[0]

        def master_folder(base_path: Path) -> Path:
            return base_path / source_stem_for_measurement()

        # When an explicit output root is provided, honour it but still nest
        # JSON/pssession outputs under a source-named master folder.
        if config.output_path is not None:
            if config.input_source in ("json", "pssession") and config.input_path.is_file():
                master = master_folder(config.output_path)
            elif config.input_source in ("json", "pssession"):
                master = master_folder(config.output_path)
            else:
                master = config.output_path
            master.mkdir(parents=True, exist_ok=True)
            return master

        # For JSON/pssession inputs, nest under a master folder adjacent to the
        # source directory or file so each source file keeps its own outputs together.
        if config.input_source in ("json", "pssession"):
            master_parent = config.input_path.parent if config.input_path.is_file() else config.input_path
            master = master_folder(master_parent)
            master.mkdir(parents=True, exist_ok=True)
            return master

        # Legacy CSV single mode: output goes directly into the input folder.
        if config.analysis_mode == "single":
            return config.input_path

        # Legacy CSV batch mode: each measurement gets a subfolder inside the
        # input folder, named after the measurement.
        measurement_subfolder = config.input_path / measurement.measurement_name
        measurement_subfolder.mkdir(parents=True, exist_ok=True)
        return measurement_subfolder

    def _preprocess_sweep(self, sweep: SweepData, config: PipelineConfig) -> None:
        """Apply cut, smoothing, and baseline correction to one sweep.

        Args:
            sweep: Sweep to preprocess.
            config: Runtime preprocessing parameters.

        Raises:
            ValueError: If required raw sweep columns are absent.
        """
        # Stage 0: preserve raw current values and build a separate working
        # current used exclusively for preprocessing math.
        frame = sweep.raw_frame.copy()
        if "I" not in frame.columns or "V" not in frame.columns:
            raise ValueError(f"Sweep {sweep.file_name} must contain V and I columns.")

        # Stage 1: remove configured point ranges from start/end.
        frame = cut_points(
            frame,
            cut_start=config.preprocess.cut_start_points,
            cut_end=config.preprocess.cut_end_points,
        )

        # Capture the original unmodified current for output persistence.
        original_current = frame["I"].to_numpy(dtype=float)
        # Build a processing current that can be sign-normalized without
        # changing the saved raw current trace.
        processing_current = original_current.copy()

        # If the net current is negative, invert the processing trace only.
        current_sum = float(processing_current.sum())
        if current_sum < 0:
            processing_current = -processing_current

        # Stage 2: smooth current for robust baseline and peak operations.
        smoothed = smooth_voltammogram(
            processing_current,
            window_length=config.preprocess.smooth_window_length,
            polyorder=config.preprocess.smooth_polyorder,
        )
        # Stage 3: compute baseline and corrected signal using selected algorithm.
        corrected, baseline = baseline_subtraction(
            frame["V"].to_numpy(dtype=float),
            smoothed,
            algo=config.preprocess.baseline_algo,
            snip_expected_fwhm=config.preprocess.baseline_snip_expected_fwhm,
            rolling_ball_half_window=(
                None
                if int(config.preprocess.baseline_rolling_ball_half_window) <= 0
                else int(config.preprocess.baseline_rolling_ball_half_window)
            ),
            moving_average_window_size=config.preprocess.baseline_moving_average_window_size,
            moving_average_forward=config.preprocess.baseline_moving_average_forward,
            moving_average_max_iter=config.preprocess.baseline_moving_average_max_iter,
        )

        # Persist one raw-current column only: the original cut trace remains
        # in ``I``, while derived processing stages are written separately.
        processed = frame.copy()
        processed["I_processing"] = processing_current
        processed["I_smoothed"] = smoothed
        processed["baseline"] = baseline
        processed["I_corrected"] = corrected
        sweep.processed_frame = processed

    def _extract_sweep_parameters(self, sweep: SweepData, config: PipelineConfig) -> None:
        """Extract peak descriptors and integrals from one processed sweep.

        Args:
            sweep: Sweep with ``processed_frame`` populated.
            config: Runtime preprocessing/extraction parameters.

        Raises:
            ValueError: If preprocessing has not run yet.
        """
        if sweep.processed_frame is None:
            raise ValueError("Processed frame is required before extraction.")

        frame = sweep.processed_frame
        # Stage 4: apply optional post-preprocess cut right before peak
        # detection/integration so users can trim endpoints specifically for
        # extraction.
        frame = cut_points(
            frame,
            cut_start=config.preprocess.post_cut_start_points,
            cut_end=config.preprocess.post_cut_end_points,
        )
        sweep.processed_frame = frame
        x_values = frame["V"].to_numpy(dtype=float)
        y_values = frame["I_corrected"].to_numpy(dtype=float)

        # Detect candidate peaks and width descriptors over the full scan range.
        peak_info = find_peaks_with_widths(
            x_values,
            y_values,
            lower_bound=float(np.min(x_values)),
            upper_bound=float(np.max(x_values)),
            width=20,
        )

        # Integrate signal and baseline between detected edge pairs.
        peak_integrals: list[float] = []
        baseline_integrals: list[float] = []

        left_edges = peak_info["left_edge_indices"]
        right_edges = peak_info["right_edge_indices"]
        baseline_values = frame["baseline"].to_numpy(dtype=float)

        for left_idx, right_idx in zip(left_edges, right_edges, strict=False):
            if right_idx <= left_idx:
                peak_integrals.append(0.0)
                baseline_integrals.append(0.0)
                continue

            peak_integrals.append(integrate_simpson(x_values, y_values, int(left_idx), int(right_idx)))
            baseline_integrals.append(integrate_simpson(x_values, baseline_values, int(left_idx), int(right_idx)))

        peak_info["integrated_peak_areas"] = np.asarray(peak_integrals, dtype=float)
        peak_info["integrated_baseline_areas"] = np.asarray(baseline_integrals, dtype=float)
        peak_info["integrated_peak_minus_baseline"] = (
            peak_info["integrated_peak_areas"] - peak_info["integrated_baseline_areas"]
        )

        if config.peak_tagging.enabled:
            peak_info["peak_group"] = self._assign_peak_groups(
                peak_potentials=np.asarray(peak_info.get("peak_potentials", []), dtype=float),
                windows=config.peak_tagging.windows,
            )

        sweep.average_baseline = float(np.mean(baseline_values))
        sweep.extracted_peak_parameters = peak_info

    @staticmethod
    def _assign_peak_groups(
        peak_potentials: np.ndarray,
        windows: list[PeakTagWindowConfig],
    ) -> np.ndarray:
        """Map each detected peak potential to a configured peak-group name.

        Overlap behavior:
            If a peak falls within multiple windows, choose the tag whose
            window center is closest to the peak location.
        """
        if len(peak_potentials) == 0:
            return np.asarray([], dtype=object)

        if not windows:
            return np.asarray([""] * len(peak_potentials), dtype=object)

        groups: list[str] = []
        for peak_x in peak_potentials:
            matches: list[tuple[str, float]] = []
            for window in windows:
                lower = min(window.min_location, window.max_location)
                upper = max(window.min_location, window.max_location)
                if lower <= float(peak_x) <= upper:
                    center = (lower + upper) / 2.0
                    matches.append((window.name, center))

            if not matches:
                groups.append("")
                continue

            best_name = min(matches, key=lambda item: abs(float(peak_x) - item[1]))[0]
            groups.append(best_name)

        return np.asarray(groups, dtype=object)

    def _build_measurement_table(self, measurement: Measurement) -> pd.DataFrame:
        """Build the extracted-parameter table for one measurement.

        Args:
            measurement: Measurement containing sweeps with extracted peaks.

        Returns:
            pd.DataFrame: Measurement-level extracted parameter table enriched
            with workflow metadata columns.
        """
        labels = np.asarray([str(sweep.qualifiers.get("Label", "Unknown")) for sweep in measurement.sweeps])
        curve_indices = np.asarray([float(sweep.qualifiers.get("CurveIndex", 0.0)) for sweep in measurement.sweeps])

        peak_info_list: list[dict[str, np.ndarray]] = []
        for sweep in measurement.sweeps:
            if sweep.extracted_peak_parameters is None:
                raise ValueError("All sweeps must have extracted parameters before table build.")
            peak_info_list.append(sweep.extracted_peak_parameters)

        # Build base table from per-sweep peak dictionaries.
        table = build_analyte_data_table(labels, peak_info_list, curve_indices)

        # Replicate sweep-level metadata across each peak row for retro-analysis.
        metadata_columns = {
            "Date": [],
            "SourceTime": [],
            "sweep": [],
            "CurveIndex": [],
            "MeasurementTitle": [],
            "SourceStem": [],
        }

        for sweep in measurement.sweeps:
            if sweep.extracted_peak_parameters is None:
                continue

            row_count = self._peak_row_count(sweep.extracted_peak_parameters)
            if row_count <= 0:
                continue

            qualifiers = sweep.qualifiers
            metadata_columns["Date"].extend([str(qualifiers.get("Date", ""))] * row_count)
            metadata_columns["SourceTime"].extend([str(qualifiers.get("SourceTime", ""))] * row_count)
            sweep_value = int(qualifiers.get("sweep", 1))
            metadata_columns["sweep"].extend([sweep_value] * row_count)
            metadata_columns["CurveIndex"].extend([int(qualifiers.get("CurveIndex", 0))] * row_count)
            metadata_columns["MeasurementTitle"].extend([str(qualifiers.get("MeasurementTitle", ""))] * row_count)
            metadata_columns["SourceStem"].extend([str(qualifiers.get("SourceStem", ""))] * row_count)

        for column_name, values in metadata_columns.items():
            if len(values) == len(table):
                table[column_name] = values

        return table

    @staticmethod
    def _append_pooled_extracted_table(
        extracted_dir: Path,
        extracted_table: pd.DataFrame,
        initialized_dirs: set[Path],
    ) -> None:
        """Append one measurement table to a pooled per-folder CSV.

        Args:
            extracted_dir: Destination ``Extracted Peak Parameters`` folder.
            extracted_table: One measurement extracted-parameter table.
            initialized_dirs: Tracks folders already initialized this run.
        """
        pooled_path = extracted_dir / "pooled_extracted_parameters.csv"

        if extracted_dir not in initialized_dirs:
            # Remove legacy per-sweep CSVs so the output folder retains a single
            # authoritative extracted-parameter table for the current run.
            for legacy_csv in extracted_dir.glob("*_extracted parameters.csv"):
                legacy_csv.unlink(missing_ok=True)

            # Reset pooled output for this run when file already exists.
            pooled_path.unlink(missing_ok=True)
            extracted_table.to_csv(pooled_path, index=False)
            initialized_dirs.add(extracted_dir)
            return

        extracted_table.to_csv(pooled_path, index=False, mode="a", header=False)

    @staticmethod
    def _append_batch_pooled_table(
        config: PipelineConfig,
        measurement_name: str,
        extracted_table: pd.DataFrame,
        is_initialized: bool,
    ) -> bool:
        """Append one measurement table to the batch pooled CSV.

        Args:
            config: Runtime pipeline config.
            measurement_name: Source measurement name tag.
            extracted_table: Measurement-level extracted table.
            is_initialized: Whether pooled batch file exists for this run.

        Returns:
            bool: Updated initialization state.
        """
        batch_root = config.output_path if config.output_path is not None else config.input_path
        batch_analysis_folder = batch_root / "Batch Analysis"
        pooled_params_folder = batch_analysis_folder / "pooled_extracted_params"
        pooled_params_folder.mkdir(parents=True, exist_ok=True)
        pooled_path = pooled_params_folder / "pooled_extracted_params.csv"

        tagged = extracted_table.copy()
        tagged["Measurement"] = np.repeat(measurement_name, len(tagged))

        if not is_initialized:
            pooled_path.unlink(missing_ok=True)
            tagged.to_csv(pooled_path, index=False)
            return True

        tagged.to_csv(pooled_path, index=False, mode="a", header=False)
        return True

    def _render_pooled_drift_visualizations(
        self,
        config: PipelineConfig,
        visualization_dirs_by_extracted_dir: dict[Path, Path],
    ) -> None:
        """Render drift plots from pooled extracted tables per output folder.

        Args:
            config: Runtime visualization configuration.
            visualization_dirs_by_extracted_dir: Mapping from extracted-table
                folders to visualization output folders.
        """
        if not (config.visualization.drift_1d or config.visualization.drift_2d):
            print("[PROGRESS] Skipping pooled drift plots (both drift toggles are disabled).", flush=True)
            return

        for extracted_dir, visualization_dir in visualization_dirs_by_extracted_dir.items():
            pooled_path = extracted_dir / "pooled_extracted_parameters.csv"
            if not pooled_path.exists():
                print(
                    f"[PROGRESS] Skipping pooled drift plots (missing table): {pooled_path}",
                    flush=True,
                )
                continue

            # Remove stale per-measurement drift figures so each run keeps
            # exactly one pooled 1D/2D drift output in this folder.
            for stale_plot in visualization_dir.glob("*_peak_coords_time_drift.png"):
                stale_plot.unlink(missing_ok=True)
            for stale_plot in visualization_dir.glob("*_peak_coords_dual_axis_vs_time.png"):
                stale_plot.unlink(missing_ok=True)
            (visualization_dir / "2D peak coordinate time drift.png").unlink(missing_ok=True)
            (visualization_dir / "1D peak coordinate time drift.png").unlink(missing_ok=True)

            try:
                pooled_table = pd.read_csv(pooled_path)
            except Exception:
                print(
                    f"[PROGRESS] Skipping pooled drift plots (failed to read table): {pooled_path}",
                    flush=True,
                )
                continue

            if pooled_table.empty:
                print(
                    f"[PROGRESS] Skipping pooled drift plots (empty table): {pooled_path}",
                    flush=True,
                )
                continue

            if config.visualization.drift_2d:
                render_2d_peak_drift(
                    pooled_table,
                    visualization_dir,
                    output_filename="2D peak coordinate time drift.png",
                )
                print(
                    f"[PROGRESS] Saved 2D pooled drift plot: {visualization_dir / '2D peak coordinate time drift.png'}",
                    flush=True,
                )

            if config.visualization.drift_1d:
                render_1d_peak_drift(
                    pooled_table,
                    visualization_dir,
                    output_filename="1D peak coordinate time drift.png",
                )
                print(
                    f"[PROGRESS] Saved 1D pooled drift plot: {visualization_dir / '1D peak coordinate time drift.png'}",
                    flush=True,
                )

    @staticmethod
    def _peak_row_count(peak_info: dict[str, np.ndarray]) -> int:
        """Return the first available row-count in a peak-info payload.

        :param peak_info: Dictionary of per-peak arrays produced by feature
            extraction.
        :type peak_info: dict[str, np.ndarray]
        :return: Number of rows represented by the first sized value.
        :rtype: int
        """
        for values in peak_info.values():
            try:
                return len(values)
            except TypeError:
                continue
        return 0

    def _render_selected_visualizations(
        self,
        measurement: Measurement,
        extracted_table: pd.DataFrame,
        visualization_dir: Path,
        config: PipelineConfig,
        measurement_index: int,
        render_drift: bool = True,
    ) -> None:
        """Dispatch optional visualization renderers for one measurement.

        :param measurement: Measurement with processed sweeps.
        :type measurement: Measurement
        :param extracted_table: Extracted parameter table for plotting.
        :type extracted_table: pd.DataFrame
        :param visualization_dir: Destination directory for image outputs.
        :type visualization_dir: Path
        :param config: Runtime visualization switches.
        :type config: PipelineConfig
        :param measurement_index: Filename tag used to prevent collisions in
            shared output folders.
        :type measurement_index: int
        :param render_drift: Whether to render drift plots from this
            measurement-level table.
        :type render_drift: bool
        :return: None
        :rtype: None
        """
        # Pairplot mode intentionally emits two related visual products:
        # the pairwise matrix and the 2D peak-coordinate density view.
        if config.visualization.pairplot:
            render_pairplot(extracted_table, visualization_dir, measurement_index)
            render_peak_coordinate_density(extracted_table, visualization_dir, measurement_index)

        # Drift views are independent toggles so users can run either form
        # (2D scatter or 1D dual-axis) without requiring the other.
        if render_drift and config.visualization.drift_2d:
            render_2d_peak_drift(extracted_table, visualization_dir, measurement_index)

        if render_drift and config.visualization.drift_1d:
            render_1d_peak_drift(extracted_table, visualization_dir, measurement_index)

        # Overlay plots consume sweep-level processed traces, so they are
        # rendered from the measurement object rather than extracted_table.
        if config.visualization.overlay_scans:
            render_overlay_scans(measurement, visualization_dir, measurement_index)

        # Preprocessing overview shows raw/smoothed/baseline and corrected side
        # by side for diagnostic review of signal processing quality.
        if config.visualization.preprocessing_overview:
            render_preprocessing_overview(measurement, visualization_dir, measurement_index)

    def _save_processed_sweep_table(self, processed_dir: Path, measurement: Measurement, measurement_index: int) -> None:
        """Persist one wide processed voltammogram CSV per sweep.

        The output table contains a shared potential axis ``V`` and one block
        of curve-index-suffixed columns per curve in the sweep, for example:
        ``I_1``, ``I_processing_1``, ..., ``I_corrected_1``.

        :param processed_dir: Directory for processed sweep CSV files.
        :type processed_dir: Path
        :param measurement: Measurement containing processed curve components
            for one sweep.
        :type measurement: Measurement
        :param measurement_index: Zero-based sweep index used by legacy
            filename conventions.
        :type measurement_index: int
        :return: None
        :rtype: None
        """
        processed_sweeps = [sweep for sweep in measurement.sweeps if sweep.processed_frame is not None]
        if not processed_sweeps:
            return

        # Remove legacy per-curve processed outputs for this sweep so the
        # folder reflects the new one-file-per-sweep layout.
        for legacy_csv in processed_dir.glob(f"{measurement_index}_*_PROCESSED.csv"):
            legacy_csv.unlink(missing_ok=True)

        required_columns = ["V", "I", "I_processing", "I_smoothed", "baseline", "I_corrected"]
        wide_table: pd.DataFrame | None = None

        for sweep in sorted(processed_sweeps, key=lambda item: int(item.qualifiers.get("CurveIndex", 0))):
            frame = sweep.processed_frame
            if frame is None:
                continue

            if any(column not in frame.columns for column in required_columns):
                continue

            curve_index = int(sweep.qualifiers.get("CurveIndex", 0))
            curve_table = frame[required_columns].copy()
            curve_table = curve_table.rename(
                columns={
                    "I": f"I_{curve_index}",
                    "I_processing": f"I_processing_{curve_index}",
                    "I_smoothed": f"I_smoothed_{curve_index}",
                    "baseline": f"baseline_{curve_index}",
                    "I_corrected": f"I_corrected_{curve_index}",
                }
            )

            if wide_table is None:
                wide_table = curve_table
            else:
                wide_table = pd.merge(wide_table, curve_table, on="V", how="outer", sort=True)

        if wide_table is None or wide_table.empty:
            return

        wide_table = wide_table.sort_values("V").reset_index(drop=True)
        sweep_index = int(processed_sweeps[0].qualifiers.get("sweep", measurement_index + 1))
        tagged_filename = f"{sweep_index}_PROCESSED.csv"
        wide_table.to_csv(processed_dir / tagged_filename, index=False)

    def _save_sweep_info_pickle(self, sweep_info_dir: Path, sweep: SweepData, measurement_index: int, curve_index: int) -> None:
        """Persist one sweep metadata pickle with tagged filename.

        :param sweep_info_dir: Directory for per-sweep metadata pickle files.
        :type sweep_info_dir: Path
        :param sweep: Sweep whose metadata/extraction payload is persisted.
        :type sweep: SweepData
        :param measurement_index: Measurement index tag for output naming.
        :type measurement_index: int
        :param curve_index: Curve index tag for output naming.
        :type curve_index: int
        :return: None
        :rtype: None
        """
        # Build deterministic filename tags first so we can safely write into
        # shared folders across all measurements in one source file.
        stem = Path(sweep.file_name).stem
        tagged_filename = f"{measurement_index}_{curve_index}_{stem}_sweep_info.pkl"

        # Persist enough context to reconstruct sweep provenance and debug
        # extraction outputs without re-running preprocessing.
        save_pickle(
            {
                "file": sweep.file_name,
                "qualifiers": sweep.qualifiers,
                "average_baseline": sweep.average_baseline,
                "extracted_peak_parameters": sweep.extracted_peak_parameters,
            },
            sweep_info_dir / tagged_filename,
        )


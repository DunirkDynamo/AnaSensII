"""Qt GUI application shell for AnaSens2.

This module owns the top-level Qt window, the tab bar, and all
inter-component wiring.  Analysis work is intentionally executed in a
separate process (via :mod:`anasens.interfaces.pipeline_launcher`) so
the GUI event loop remains responsive during long runs.

Progress messages are exchanged over stdout of the subprocess:
lines prefixed with ``[PROGRESS]`` update the status banner; all other
lines are appended to the log panel.
"""

from __future__ import annotations

import json
import sys

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QMainWindow,
    QTabWidget,
    QVBoxLayout,
)

from anasens.interfaces.gui_views.curve_builder_tab import CurveBuilderTab
from anasens.interfaces.gui_views.explore_tab import ExploreTab
from anasens.interfaces.gui_views.inverse_estimation_tab import InverseEstimationTab
from anasens.interfaces.gui_views.pipeline_tab import PipelineRunRequest, PipelineTab
from anasens.interfaces.gui_views.calibrator_tab import CalibratorTab

from anasens.interfaces.theme import SYNTHWAVE_STYLESHEET, SynthwaveBackdrop


class AnaSensWindow(QMainWindow):
    """Main Qt application window for AnaSens2.

    Hosts the tabbed interface and owns the :class:`~PySide6.QtCore.QProcess`
    used to spawn the analysis pipeline subprocess.  Progress output from
    the subprocess is streamed line-by-line to the pipeline tab log and
    status label.
    """

    def __init__(self) -> None:
        super().__init__()
        self._process: QProcess | None = None
        self._process_output_buffer = ""
        self._process_stderr_buffer = ""

        self.setWindowTitle("AnaSens2")
        self.resize(1420, 900)
        self.setMinimumSize(1200, 780)

        self._configure_style()
        self._build_ui()

    def _configure_style(self) -> None:
        """Apply the shared synthwave stylesheet to the main window."""
        self.setStyleSheet(SYNTHWAVE_STYLESHEET)

    def _build_ui(self) -> None:
        backdrop = SynthwaveBackdrop(self)
        self.setCentralWidget(backdrop)

        outer_layout = QVBoxLayout(backdrop)
        outer_layout.setContentsMargins(16, 16, 16, 16)
        outer_layout.setSpacing(10)

        tab_card = QFrame(backdrop)
        tab_card.setObjectName("card")
        tab_layout = QVBoxLayout(tab_card)
        tab_layout.setContentsMargins(12, 12, 12, 12)
        tab_layout.setSpacing(10)

        self.tabs = QTabWidget(tab_card)
        self.pipeline_tab = PipelineTab(self.tabs)
        self.explore_tab = ExploreTab(self.tabs)
        self.curve_tab = CurveBuilderTab(self.tabs)
        self.inverse_tab = InverseEstimationTab(self.tabs)
        self.calibrator_tab = CalibratorTab(self.tabs)

        self.tabs.addTab(self.pipeline_tab, "Pipeline")
        self.tabs.addTab(self.explore_tab, "Explore")
        self.tabs.addTab(self.curve_tab, "Curve Builder")
        self.tabs.addTab(self.inverse_tab, "Inverse Estimation")
        self.tabs.addTab(self.calibrator_tab, "Calibrator")

        tab_layout.addWidget(self.tabs)
        outer_layout.addWidget(tab_card, 1)

        self.pipeline_tab.runRequested.connect(self._launch_native_pipeline)

    def _launch_native_pipeline(self, request: PipelineRunRequest) -> None:
        """Spawn the analysis pipeline in a subprocess from a run request.

        The pipeline runs out-of-process so the Qt event loop is never
        blocked.  All subprocess stdout/stderr is routed to the pipeline
        tab log via :meth:`_read_process_output`.

        Args:
            request: Snapshot of the current pipeline tab settings.
        """
        if not request.input_folder:
            self.pipeline_tab.append_log("Select an input path before running the pipeline.")
            return

        self.pipeline_tab.append_log(
            "Launching native pipeline in a separate process so the Qt shell stays responsive..."
        )
        self.pipeline_tab.append_log(
            self._format_pipeline_request_log(request)
        )

        if self._process is not None:
            self._process.deleteLater()

        self._process = QProcess(self)
        self._process_output_buffer = ""
        self._process_stderr_buffer = ""
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self._process.readyReadStandardOutput.connect(self._read_process_output)
        self._process.readyReadStandardError.connect(self._read_process_error)
        self._process.finished.connect(lambda *_: self._process_finished())

        args = [
            "-m",
            "anasens.interfaces.pipeline_launcher",
            "--input-folder",
            request.input_folder,
            "--input-source",
            request.input_source,
            "--analysis-mode",
            request.analysis_mode,
            "--cut-start-points",
            str(request.cut_start_points),
            "--cut-end-points",
            str(request.cut_end_points),
            "--post-cut-start-points",
            str(request.post_cut_start_points),
            "--post-cut-end-points",
            str(request.post_cut_end_points),
            "--smooth-window-length",
            str(request.smooth_window_length),
            "--smooth-polyorder",
            str(request.smooth_polyorder),
            "--baseline-algo",
            str(request.baseline_algo),
            "--baseline-snip-expected-fwhm",
            str(request.baseline_snip_expected_fwhm),
            "--baseline-rolling-ball-half-window",
            str(request.baseline_rolling_ball_half_window),
            "--baseline-moving-average-window-size",
            str(request.baseline_moving_average_window_size),
            "--baseline-moving-average-max-iter",
            str(request.baseline_moving_average_max_iter),
            "--baseline-moving-average-forward"
            if request.baseline_moving_average_forward
            else "--no-baseline-moving-average-forward",
            "--no-pairplot",
            "--drift-2d" if request.drift_2d else "--no-drift-2d",
            "--drift-1d" if request.drift_1d else "--no-drift-1d",
            "--overlay-scans" if request.overlay_scans else "--no-overlay-scans",
            "--preprocessing-overview" if request.preprocessing_overview else "--no-preprocessing-overview",
            "--peak-tagging" if request.peak_tagging_enabled else "--no-peak-tagging",
            "--peak-tag-windows-json",
            json.dumps(request.peak_tag_windows),
        ]
        self._process.start(sys.executable, args)
        self.pipeline_tab.set_running_state(True)

    def _format_pipeline_request_log(self, request: PipelineRunRequest) -> str:
        if request.baseline_algo == "moving_average":
            baseline_summary = "baseline(moving_average window/forward/max_iter)={}/{}/{}".format(
                request.baseline_moving_average_window_size,
                request.baseline_moving_average_forward,
                request.baseline_moving_average_max_iter,
            )
        elif request.baseline_algo == "rolling_ball":
            baseline_summary = "baseline(rolling_ball half_window)={}".format(request.baseline_rolling_ball_half_window)
        else:
            baseline_summary = "baseline(snip FWHM)={}".format(request.baseline_snip_expected_fwhm)

        return "Requested mode={} | cut(start/end)={}/{} | post-cut(start/end)={}/{} | smooth(window/polyorder)={}/{} | peak-tagging={} (windows={}) | {} | folder={}".format(
            request.analysis_mode,
            request.cut_start_points,
            request.cut_end_points,
            request.post_cut_start_points,
            request.post_cut_end_points,
            request.smooth_window_length,
            request.smooth_polyorder,
            request.peak_tagging_enabled,
            len(request.peak_tag_windows),
            baseline_summary,
            f"source={request.input_source}, path={request.input_folder or '[not set]'}",
        )

    def _read_process_output(self) -> None:
        """Read available subprocess output and route to the log and status banner.

        Buffers partial lines across multiple ``readyReadStandardOutput``
        signals so that multi-line progress messages are always delivered
        as complete lines to :meth:`_handle_process_line`.
        """
        if not self._process:
            return
        output = bytes(self._process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not output:
            return

        self._process_output_buffer += output
        lines = self._process_output_buffer.splitlines(keepends=True)

        if lines and not lines[-1].endswith(("\n", "\r")):
            self._process_output_buffer = lines[-1]
            lines = lines[:-1]
        else:
            self._process_output_buffer = ""

        for raw_line in lines:
            line = raw_line.rstrip("\r\n")
            if line:
                self._handle_process_line(line)

    def _read_process_error(self) -> None:
        """Read available subprocess stderr and route to the log.

        Buffers partial lines across multiple ``readyReadStandardError``
        signals so that multi-line error messages are always delivered
        as complete lines to :meth:`_handle_process_line`.
        """
        if not self._process:
            return
        error_output = bytes(self._process.readAllStandardError()).decode("utf-8", errors="replace")
        if not error_output:
            return

        self._process_stderr_buffer += error_output
        lines = self._process_stderr_buffer.splitlines(keepends=True)

        if lines and not lines[-1].endswith(("\n", "\r")):
            self._process_stderr_buffer = lines[-1]
            lines = lines[:-1]
        else:
            self._process_stderr_buffer = ""

        for raw_line in lines:
            line = raw_line.rstrip("\r\n")
            if line:
                self._handle_process_line(f"[ERROR] {line}")

    def _handle_process_line(self, line: str) -> None:
        """Route one decoded output line to the log panel and optionally the status bar.

        Lines prefixed with ``[PROGRESS]`` additionally update the
        pipeline tab status label so the user sees live measurement
        counters without scrolling the log.  All other lines are appended
        to the log panel.

        Args:
            line: Decoded, stripped output line from the subprocess.
        """
        if line.startswith("[PROGRESS] "):
            self.pipeline_tab.set_status_message(line.removeprefix("[PROGRESS] "))
        # Always append to log, whether it's a progress line, regular output, or error
        self.pipeline_tab.append_log(line)

    def _process_finished(self) -> None:
        if self._process_output_buffer.strip():
            self._handle_process_line(self._process_output_buffer.strip())
        if self._process_stderr_buffer.strip():
            self._handle_process_line(f"[ERROR] {self._process_stderr_buffer.strip()}")
        self._process_output_buffer = ""
        self._process_stderr_buffer = ""
        self.pipeline_tab.set_running_state(False)
        self.pipeline_tab.append_log("Native pipeline process finished.")


def launch_gui() -> None:
    """Launch the Qt GUI application."""
    application = QApplication.instance()
    owns_application = application is None
    if application is None:
        application = QApplication(sys.argv)

    window = AnaSensWindow()
    window.show()
    if owns_application:
        application.exec()

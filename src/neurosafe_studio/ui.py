"""Light bilingual PySide6 interface; all backend callbacks arrive as Qt signals."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .backend import StudioBackend
from .config import EXPERIMENT_SCENARIOS, SCENARIOS, LaunchSpec, parse_seeds, windows_to_wsl_path
from .experiments import ExperimentPlan

STYLE = """
QMainWindow, QWidget { background: #f4f7fa; color: #172733; font-size: 13px; }
QGroupBox { background: white; border: 1px solid #d7e0e7; border-radius: 8px;
            margin-top: 12px; padding: 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #244b63; }
QPushButton { background: #e9f0f5; border: 1px solid #c4d2dc; border-radius: 5px;
              padding: 7px 12px; min-height: 20px; }
QPushButton:hover { background: #dce9f1; }
QPushButton:pressed { background: #cadde8; }
QPushButton#primary { background: #176b87; color: white; border-color: #176b87; }
QPushButton#danger { background: #b4232d; color: white; border-color: #b4232d; }
QPushButton#release { background: #fff0ee; color: #8f2028; border-color: #dcaaa7; }
QLineEdit, QComboBox, QSpinBox, QPlainTextEdit, QTableWidget {
    background: white; border: 1px solid #cbd7df; border-radius: 4px; padding: 4px;
}
QTabWidget::pane { border: 1px solid #d7e0e7; background: #f4f7fa; }
QTabBar::tab { background: #e4ebf0; padding: 9px 18px; }
QTabBar::tab:selected { background: white; color: #176b87; }
QLabel#title { font-size: 24px; font-weight: 700; color: #153f55; }
QLabel#subtitle { color: #58707f; }
QLabel#ready { color: #14734c; font-weight: 700; }
QLabel#offline { color: #8a4b24; font-weight: 700; }
QHeaderView::section { background: #e9eff3; border: 0; padding: 6px; }
"""


class StudioSignals(QObject):
    log = Signal(str, str)
    snapshot = Signal(dict)
    connection = Signal(bool)
    ack = Signal(dict)
    experiment = Signal(dict)
    error = Signal(str)


class FunctionThread(QThread):
    """Run potentially blocking process setup outside the GUI thread."""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, function: Callable[[], Any], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.function = function

    def run(self) -> None:
        try:
            value = self.function()
        except Exception as exc:  # noqa: BLE001 - GUI boundary reports all worker failures
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(value)


class MainWindow(QMainWindow):
    def __init__(self, backend: StudioBackend) -> None:
        super().__init__()
        self.backend = backend
        self.signals = StudioSignals()
        self._workers: list[FunctionThread] = []
        self._experiment_snapshot: dict[str, Any] | None = None
        self.setWindowTitle("NeuroSafe Studio — المحاكاة الآمنة")
        self.resize(1280, 860)
        self.setStyleSheet(STYLE)
        self._build_ui()
        self._wire_backend()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh_telemetry)
        self.timer.start(500)
        self._refresh_telemetry()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        title = QLabel("NeuroSafe Studio")
        title.setObjectName("title")
        root.addWidget(title)
        subtitle = QLabel("ROS 2 + Gazebo over WSL2  |  إدارة محاكاة ROS 2 وGazebo عبر WSL2")
        subtitle.setObjectName("subtitle")
        root.addWidget(subtitle)

        status_row = QHBoxLayout()
        self.companion_label = QLabel()
        self.ros_label = QLabel()
        self.gazebo_label = QLabel()
        self.domain_label = QLabel(f"ROS_DOMAIN_ID: {self.backend.config.ros_domain_id}  •  localhost only")
        for label in (self.companion_label, self.ros_label, self.gazebo_label, self.domain_label):
            status_row.addWidget(label)
        status_row.addStretch(1)
        root.addLayout(status_row)

        tabs = QTabWidget()
        tabs.addTab(self._control_tab(), "Control / التحكم")
        tabs.addTab(self._experiment_tab(), "Experiments / التجارب")
        tabs.addTab(self._logs_tab(), "Logs / السجلات")
        root.addWidget(tabs, 1)
        boundary = QLabel(
            "SIMULATION ONLY — no hardware devices or physical actuators are supported.\n"
            "للمحاكاة فقط — لا يدعم التطبيق أجهزة حقيقية أو مشغّلات مادية، والقياسات غير المتاحة تظهر unavailable."
        )
        boundary.setStyleSheet("color: #8f2028; padding: 6px;")
        root.addWidget(boundary)
        self.setCentralWidget(central)

    def _control_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        splitter = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        settings_box = QGroupBox("Simulation / إعداد المحاكاة")
        form = QFormLayout(settings_box)
        self.platform_combo = QComboBox()
        self.platform_combo.addItem("Robot / روبوت", "robot")
        self.platform_combo.addItem("Wheelchair / كرسي متحرك", "wheelchair")
        self.world_combo = QComboBox()
        self.world_combo.addItem("Basic / أساسي", "basic")
        self.world_combo.addItem("Terrain / تضاريس", "terrain")
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Integrated / محاكاة متكاملة", "integrated")
        self.mode_combo.addItem("EEG replay / إعادة تسجيل EEG", "eeg_replay")
        self.scenario_combo = QComboBox()
        for scenario in SCENARIOS:
            self.scenario_combo.addItem(scenario, scenario)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(1, 999_999)
        self.seed_spin.setValue(1)
        self.predictions_edit = QLineEdit()
        self.predictions_edit.setPlaceholderText("/absolute/wsl/path/predictions.csv")
        self.browse_predictions = QPushButton("Browse / اختيار")
        self.browse_predictions.clicked.connect(self._browse_predictions)
        predictions_row = QHBoxLayout()
        predictions_row.addWidget(self.predictions_edit, 1)
        predictions_row.addWidget(self.browse_predictions)
        predictions_widget = QWidget()
        predictions_widget.setLayout(predictions_row)
        form.addRow("Platform / المنصة", self.platform_combo)
        form.addRow("World / العالم", self.world_combo)
        form.addRow("Mode / النمط", self.mode_combo)
        form.addRow("Scenario / السيناريو", self.scenario_combo)
        form.addRow("Seed / البذرة", self.seed_spin)
        form.addRow("EEG CSV / ملف EEG", predictions_widget)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()
        left_layout.addWidget(settings_box)

        process_box = QGroupBox("Processes / العمليات")
        processes = QVBoxLayout(process_box)
        self.start_all_button = QPushButton("Start all / تشغيل الكل")
        self.start_all_button.setObjectName("primary")
        self.start_gazebo_button = QPushButton("Start Gazebo / تشغيل Gazebo")
        self.start_ros_button = QPushButton("Start ROS / تشغيل ROS")
        self.streamlit_button = QPushButton("Open Live Demonstration / فتح العرض المباشر")
        self.build_button = QPushButton("Build workspace (colcon) / بناء مساحة العمل")
        self.stop_all_button = QPushButton("Stop owned processes / إيقاف عمليات التطبيق")
        for button in (
            self.start_all_button,
            self.start_gazebo_button,
            self.start_ros_button,
            self.streamlit_button,
            self.build_button,
            self.stop_all_button,
        ):
            processes.addWidget(button)
        self.start_all_button.clicked.connect(lambda: self._run_async(lambda: self.backend.start_all(self._spec())))
        self.start_gazebo_button.clicked.connect(lambda: self._run_async(lambda: self.backend.start_gazebo(self._spec())))
        self.start_ros_button.clicked.connect(lambda: self._run_async(lambda: self.backend.start_ros(self._spec())))
        self.streamlit_button.clicked.connect(lambda: self._run_async(self.backend.open_streamlit))
        self.build_button.clicked.connect(lambda: self._run_async(self.backend.build_workspace))
        self.stop_all_button.clicked.connect(lambda: self._run_async(self.backend.stop_all))
        left_layout.addWidget(process_box)

        safety_box = QGroupBox("Safety and mission / السلامة والمهمة")
        safety = QVBoxLayout(safety_box)
        self.emergency_button = QPushButton("EMERGENCY STOP / إيقاف طارئ")
        self.emergency_button.setObjectName("danger")
        self.release_button = QPushButton("Release emergency stop / تحرير الإيقاف الطارئ")
        self.release_button.setObjectName("release")
        self.pause_button = QPushButton("Pause / إيقاف مؤقت")
        self.resume_button = QPushButton("Resume / استئناف")
        self.reset_button = QPushButton("Reset / إعادة ضبط")
        for button in (self.emergency_button, self.release_button, self.pause_button, self.resume_button, self.reset_button):
            safety.addWidget(button)
        self.emergency_button.clicked.connect(lambda: self._command_future(self.backend.emergency_stop()))
        self.release_button.clicked.connect(lambda: self._command_future(self.backend.release_emergency_stop()))
        self.pause_button.clicked.connect(lambda: self._command_future(self.backend.command("pause")))
        self.resume_button.clicked.connect(lambda: self._command_future(self.backend.command("resume")))
        self.reset_button.clicked.connect(lambda: self._command_future(self.backend.command("reset")))
        left_layout.addWidget(safety_box)
        left_layout.addStretch(1)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        telemetry_box = QGroupBox("Actual telemetry / الحالة الفعلية")
        telemetry_layout = QVBoxLayout(telemetry_box)
        self.telemetry_table = QTableWidget(6, 3)
        self.telemetry_table.setHorizontalHeaderLabels(["Signal / الإشارة", "State / الحالة", "Age (s) / العمر"])
        self.telemetry_table.verticalHeader().setVisible(False)
        self.telemetry_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.telemetry_fields = ("status", "eeg", "odometry", "front_lidar", "rear_lidar", "cmd_vel")
        for row, name in enumerate(self.telemetry_fields):
            self.telemetry_table.setItem(row, 0, QTableWidgetItem(name))
        telemetry_layout.addWidget(self.telemetry_table)
        self.nodes_label = QLabel("ROS nodes / العقد: unavailable")
        self.nodes_label.setWordWrap(True)
        telemetry_layout.addWidget(self.nodes_label)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumBlockCount(80)
        telemetry_layout.addWidget(self.details)
        right_layout.addWidget(telemetry_box)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([470, 700])
        layout.addWidget(splitter)
        return tab

    def _experiment_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        box = QGroupBox("integrated-sim — actual WSL runs / تشغيل فعلي عبر WSL")
        form = QFormLayout(box)
        self.seeds_edit = QLineEdit(", ".join(str(seed) for seed in range(1, 11)))
        self.seeds_edit.setToolTip("Editable unique positive seeds / بذور موجبة فريدة قابلة للتعديل")
        form.addRow("Seeds / البذور", self.seeds_edit)
        self.experiment_scenario = QComboBox()
        for scenario in EXPERIMENT_SCENARIOS:
            self.experiment_scenario.addItem(scenario, scenario)
        form.addRow("Experiment scenario / سيناريو التجربة", self.experiment_scenario)
        self.experiment_info = QLabel(
            "Runs the real 2-D neurosafe integrated-sim CLI in .venv-wsl. Exports settings, Git commit, "
            "return codes and real stdout. JSON results remain unavailable unless emitted by the run.\n"
            "يشغّل أمر integrated-sim الحقيقي داخل بيئة WSL، ولا تُنشأ نتائج بديلة عند غيابها."
        )
        self.experiment_info.setWordWrap(True)
        form.addRow(self.experiment_info)
        layout.addWidget(box)
        buttons = QHBoxLayout()
        self.experiment_start = QPushButton("Run seeds / تشغيل البذور")
        self.experiment_start.setObjectName("primary")
        self.experiment_stop = QPushButton("Stop experiment / إيقاف التجربة")
        self.export_json_button = QPushButton("Export JSON / تصدير JSON")
        self.export_csv_button = QPushButton("Export CSV / تصدير CSV")
        for button in (self.experiment_start, self.experiment_stop, self.export_json_button, self.export_csv_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.experiment_start.clicked.connect(self._start_experiment)
        self.experiment_stop.clicked.connect(lambda: self._run_async(self.backend.experiments.stop))
        self.export_json_button.clicked.connect(self._export_json)
        self.export_csv_button.clicked.connect(self._export_csv)
        self.experiment_table = QTableWidget(0, 4)
        self.experiment_table.setHorizontalHeaderLabels(["Seed / البذرة", "State / الحالة", "Exit code / رمز الخروج", "Result / النتيجة"])
        self.experiment_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.experiment_table.verticalHeader().setVisible(False)
        layout.addWidget(self.experiment_table, 1)
        return tab

    def _logs_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setMaximumBlockCount(3000)
        self.logs.setPlaceholderText("Real process and companion output / مخرجات العمليات والـcompanion الفعلية")
        layout.addWidget(self.logs)
        return tab

    def _wire_backend(self) -> None:
        self.backend.on_log = self.signals.log.emit
        self.backend.on_snapshot = self.signals.snapshot.emit
        self.backend.on_connection = self.signals.connection.emit
        self.backend.on_experiment = self.signals.experiment.emit
        self.signals.log.connect(self._append_log)
        self.signals.ack.connect(self._show_ack)
        self.signals.experiment.connect(self._update_experiment)
        self.signals.error.connect(self._show_error)

    def _mode_changed(self) -> None:
        enabled = self.mode_combo.currentData() == "eeg_replay"
        self.predictions_edit.setEnabled(enabled)
        self.browse_predictions.setEnabled(enabled)

    def _spec(self) -> LaunchSpec:
        return LaunchSpec(
            platform=self.platform_combo.currentData(),
            world=self.world_combo.currentData(),
            mode=self.mode_combo.currentData(),
            scenario=self.scenario_combo.currentData(),
            seed=self.seed_spin.value(),
            predictions_csv=self.predictions_edit.text().strip(),
        )

    def _browse_predictions(self) -> None:
        filename, _filter = QFileDialog.getOpenFileName(self, "EEG predictions CSV", "", "CSV (*.csv)")
        if filename:
            try:
                self.predictions_edit.setText(windows_to_wsl_path(filename))
            except ValueError as exc:
                self._show_error(str(exc))

    def _run_async(self, function: Callable[[], Any]) -> None:
        worker = FunctionThread(function, self)
        self._workers.append(worker)
        worker.failed.connect(self._show_error)
        worker.finished.connect(lambda worker=worker: self._forget_worker(worker))
        worker.start()

    def _forget_worker(self, worker: FunctionThread) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()

    def _command_future(self, future: Future[dict[str, Any]]) -> None:
        def done(completed: Future[dict[str, Any]]) -> None:
            try:
                ack = completed.result()
            except Exception as exc:  # noqa: BLE001 - GUI boundary reports all worker failures
                self.signals.error.emit(str(exc))
            else:
                self.signals.ack.emit(ack)

        future.add_done_callback(done)

    def _append_log(self, name: str, line: str) -> None:
        self.logs.appendPlainText(f"[{name}] {line}")

    def _show_ack(self, ack: dict[str, Any]) -> None:
        state = "OK" if ack.get("ok") else "FAILED"
        kind = "result" if ack.get("kind") == "command_result" else "ack"
        self._append_log(kind, f"{ack.get('action', 'unknown')}: {state} — {ack.get('message', '')}")

    def _show_error(self, message: str) -> None:
        self._append_log("error", message)
        QMessageBox.warning(self, "NeuroSafe Studio", message)

    @staticmethod
    def _set_state_label(label: QLabel, ready: bool, name: str) -> None:
        label.setText(f"{name}: {'ready / جاهز' if ready else 'unavailable / غير متاح'}")
        label.setObjectName("ready" if ready else "offline")
        label.style().unpolish(label)
        label.style().polish(label)

    def _refresh_telemetry(self) -> None:
        state = self.backend.telemetry()
        self._set_state_label(self.companion_label, state["companion_connected"], "Companion")
        self._set_state_label(self.ros_label, state["ros_ready"], "ROS")
        self._set_state_label(self.gazebo_label, state["gazebo_ready"], "Gazebo")
        ages = state["ages_s"]
        for row, name in enumerate(self.telemetry_fields):
            self.telemetry_table.setItem(row, 1, QTableWidgetItem(state["freshness"][name]))
            age = ages.get(name, ages.get("scan") if name == "front_lidar" else ages.get("rear_scan") if name == "rear_lidar" else None)
            self.telemetry_table.setItem(row, 2, QTableWidgetItem(str(age) if isinstance(age, (int, float)) else "unavailable"))
        self.nodes_label.setText(
            "ROS nodes / العقد: " + (json.dumps(state["nodes"], ensure_ascii=False) if state["nodes"] else "unavailable")
        )
        data = state["data"] or {}
        summary = {key: data.get(key) for key in ("timestamp", "status", "eeg", "odometry", "cmd_vel")}
        self.details.setPlainText(json.dumps(summary, ensure_ascii=False, indent=2, default=str) if data else "unavailable / غير متاح")

    def _start_experiment(self) -> None:
        try:
            plan = ExperimentPlan(
                scenario=self.experiment_scenario.currentData(),
                seeds=parse_seeds(self.seeds_edit.text()),
            )
        except ValueError as exc:
            self._show_error(str(exc))
            return
        self._run_async(lambda: self.backend.experiments.start(plan))

    def _update_experiment(self, snapshot: dict[str, Any]) -> None:
        self._experiment_snapshot = snapshot
        runs = snapshot.get("runs", [])
        self.experiment_table.setRowCount(len(runs))
        for row, run in enumerate(runs):
            result = run.get("result", "unavailable")
            values = (
                str(run.get("seed")),
                str(run.get("state")),
                str(run.get("returncode")) if run.get("returncode") is not None else "unavailable",
                json.dumps(result, ensure_ascii=False) if isinstance(result, dict) else "unavailable",
            )
            for column, value in enumerate(values):
                self.experiment_table.setItem(row, column, QTableWidgetItem(value))

    def _export_json(self) -> None:
        filename, _filter = QFileDialog.getSaveFileName(self, "Export integrated-sim JSON", "integrated-sim.json", "JSON (*.json)")
        if filename:
            self._run_async(lambda: self.backend.experiments.export_json(filename))

    def _export_csv(self) -> None:
        filename, _filter = QFileDialog.getSaveFileName(self, "Export integrated-sim CSV", "integrated-sim.csv", "CSV (*.csv)")
        if filename:
            self._run_async(lambda: self.backend.experiments.export_csv(filename))

    def closeEvent(self, event: Any) -> None:
        self.timer.stop()
        self.backend.close()
        event.accept()

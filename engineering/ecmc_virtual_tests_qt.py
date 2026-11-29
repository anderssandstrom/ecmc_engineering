"""Run existing simulation test suites explicitly; no live IOC targeting."""
import os
import signal
import sys
from pathlib import Path

from qt_compat import QtCore, QtGui, QtWidgets
from .ecmc_simulation_qt import simulation_online_environment


class VirtualTestsPanel(QtWidgets.QWidget):
    def __init__(self, repository, simulation_running, parent=None):
        super().__init__(parent)
        self.repository = Path(repository)
        self.simulation_running = simulation_running
        layout = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel("Virtual commissioning — standard test fixtures only. "
            "Tests may command simulated motion; stop any other local IOC first. "
            "Use an isolated simulation host, never a live IOC.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.suites = {}
        row = QtWidgets.QHBoxLayout()
        for name in ("offline", "inventory", "motion", "slit"):
            check = QtWidgets.QCheckBox(name.capitalize())
            check.setChecked(name == "offline")
            self.suites[name] = check
            row.addWidget(check)
        layout.addLayout(row)
        self.image = QtWidgets.QLineEdit("ecmc-dev:local")
        form = QtWidgets.QFormLayout()
        form.addRow("Prebuilt simulation image", self.image)
        self.motion_case = QtWidgets.QLineEdit()
        self.motion_case.setPlaceholderText("Optional case names, comma separated")
        form.addRow("Motion cases", self.motion_case)
        self.slit_case = QtWidgets.QLineEdit()
        self.slit_case.setPlaceholderText("Optional case groups, comma separated")
        form.addRow("Slit cases", self.slit_case)
        self.slit_loop = QtWidgets.QComboBox()
        self.slit_loop.addItems(["both", "open", "closed"])
        form.addRow("Slit loop", self.slit_loop)
        layout.addLayout(form)
        recipes = QtWidgets.QHBoxLayout()
        self.load_button = QtWidgets.QPushButton("Load scenario…")
        self.save_button = QtWidgets.QPushButton("Save scenario…")
        self.load_button.clicked.connect(self.load_recipe)
        self.save_button.clicked.connect(self.save_recipe)
        recipes.addWidget(self.load_button)
        recipes.addWidget(self.save_button)
        layout.addLayout(recipes)
        self.confirm = QtWidgets.QCheckBox("Local CA ports are reserved for these simulation fixtures")
        layout.addWidget(self.confirm)
        for field in (self.image, self.motion_case, self.slit_case):
            field.textChanged.connect(lambda *_: self.confirm.setChecked(False))
        self.slit_loop.currentTextChanged.connect(lambda *_: self.confirm.setChecked(False))
        for box in self.suites.values():
            box.toggled.connect(lambda *_: self.confirm.setChecked(False))
        self.start_button = QtWidgets.QPushButton("Run selected tests")
        self.stop_button = QtWidgets.QPushButton("Stop tests")
        self.status = QtWidgets.QLabel("Idle")
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.status, 1)
        layout.addLayout(controls)
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(10000)
        layout.addWidget(self.output, 1)
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.setProcessEnvironment(simulation_online_environment())
        self.process.setWorkingDirectory(str(self.repository))
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.failed)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.set_running(False)

    def scenario(self):
        return dict(version=1, image=self.image.text().strip(),
                    suites=[name for name, box in self.suites.items() if box.isChecked()],
                    motion_cases=[x.strip() for x in self.motion_case.text().split(",") if x.strip()],
                    slit_cases=[x.strip() for x in self.slit_case.text().split(",") if x.strip()],
                    slit_loop=self.slit_loop.currentText())

    def apply_scenario(self, data):
        from .ecmc_sim_scenarios import validate_scenario
        if self.is_running():
            raise ValueError("Stop tests before loading a scenario")
        data = validate_scenario(data)  # Validate everything before changing controls.
        self.image.setText(data["image"])
        for name, box in self.suites.items():
            box.setChecked(name in data["suites"])
        self.motion_case.setText(", ".join(data["motion_cases"]))
        self.slit_case.setText(", ".join(data["slit_cases"]))
        self.slit_loop.setCurrentText(data["slit_loop"])
        self.confirm.setChecked(False)
        self.status.setText("Scenario loaded; review and explicitly run when ready")

    def load_recipe(self):
        from .ecmc_sim_scenarios import load_scenario
        name, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load regression scenario", "", "JSON (*.json)")
        if name:
            try:
                self.apply_scenario(load_scenario(Path(name).read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                self.status.setText("Cannot load scenario: " + str(exc))

    def save_recipe(self):
        from .ecmc_sim_scenarios import dump_scenario
        try:
            text = dump_scenario(self.scenario())
            name, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save regression scenario", "scenario.json", "JSON (*.json)")
            if name:
                Path(name).write_text(text, encoding="utf-8")
                self.status.setText("Scenario saved")
        except (OSError, ValueError) as exc:
            self.status.setText("Cannot save scenario: " + str(exc))

    def is_running(self):
        return self.process.state() != QtCore.QProcess.NotRunning

    def set_running(self, running):
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        for widget in [self.load_button, self.save_button, self.image, self.confirm, self.motion_case, self.slit_case, self.slit_loop, *self.suites.values()]:
            widget.setEnabled(not running)

    def start(self):
        if self.is_running():
            return
        suites = [name for name, check in self.suites.items() if check.isChecked()]
        if not suites:
            self.status.setText("Select at least one suite")
            return
        if any(name != "offline" for name in suites):
            if self.simulation_running() or not self.confirm.isChecked():
                self.status.setText("Stop other simulation and confirm isolated localhost CA")
                return
        if not self.image.text().strip():
            self.status.setText("Specify a prebuilt image")
            return
        argv = ["-u", str(self.repository / "run_simulation_tests.py"),
                "--prebuilt", "--image", self.image.text().strip()]
        for suite in suites:
            argv.extend(("--suite", suite))
        for suite, field, option in (("motion", self.motion_case, "--motion-case"),
                                     ("slit", self.slit_case, "--slit-case")):
            if suite in suites:
                for case in field.text().split(","):
                    if case.strip():
                        argv.extend((option, case.strip()))
        if "slit" in suites:
            argv.extend(("--slit-loop", self.slit_loop.currentText()))
        self.confirm.setChecked(False)
        self.output.clear()
        self.status.setText("Running selected suites")
        self.set_running(True)
        self.process.start(sys.executable, argv)

    def read_output(self):
        cursor = self.output.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        cursor.insertText(bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace"))
        self.output.setTextCursor(cursor)

    def stop(self):
        if self.is_running():
            self.status.setText("Stopping — waiting for fixture cleanup")
            try:
                os.kill(self.process.processId(), signal.SIGINT)
            except (OSError, ValueError):
                self.process.terminate()

    def finished(self, code, status):
        self.read_output()
        self.set_running(False)
        self.status.setText("Passed" if code == 0 and status == QtCore.QProcess.NormalExit
                            else f"Tests exited: {code} — see report and log paths")

    def failed(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.set_running(False)
            self.status.setText(self.process.errorString())

    def closeEvent(self, event):
        if self.is_running():
            self.stop()
            event.ignore()
        else:
            event.accept()

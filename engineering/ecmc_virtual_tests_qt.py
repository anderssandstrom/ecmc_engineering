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
        self.confirm = QtWidgets.QCheckBox("Local CA ports are reserved for these simulation fixtures")
        layout.addWidget(self.confirm)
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

    def is_running(self):
        return self.process.state() != QtCore.QProcess.NotRunning

    def set_running(self, running):
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        for widget in [self.image, self.confirm, self.motion_case, self.slit_case, self.slit_loop, *self.suites.values()]:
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

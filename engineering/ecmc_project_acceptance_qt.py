"""Execute a trusted project checker against its already-running simulation."""
import sys
from pathlib import Path
from qt_compat import QtCore, QtGui, QtWidgets
from .ecmc_simulation_qt import simulation_online_environment


class AcceptancePanel(QtWidgets.QWidget):
    def __init__(self, checker, prefix, available, parent=None):
        super().__init__(parent)
        self.checker = Path(checker)
        self.prefix = prefix
        self.available = available
        self.cancelled = False
        layout = QtWidgets.QVBoxLayout(self)
        label = QtWidgets.QLabel(f"Project checker: {self.checker}\nSimulation IOC: {prefix} (localhost)")
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setWordWrap(True)
        layout.addWidget(label)
        self.confirm = QtWidgets.QCheckBox("Plant is ready, localhost CA is isolated, and I trust this project script")
        layout.addWidget(self.confirm)
        self.start_button = QtWidgets.QPushButton("Run acceptance checks")
        self.stop_button = QtWidgets.QPushButton("Cancel")
        self.status = QtWidgets.QLabel("Not run")
        row = QtWidgets.QHBoxLayout()
        for widget in (self.start_button, self.stop_button, self.status):
            row.addWidget(widget)
        layout.addLayout(row)
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(10000)
        layout.addWidget(self.output)
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.setWorkingDirectory(str(self.checker.parent.parent))
        env = simulation_online_environment()
        env.insert("ECMC_SIM_IOC", prefix)
        self.process.setProcessEnvironment(env)
        self.timeout = QtCore.QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.timeout.connect(self.cancel)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.failed)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.cancel)
        self.confirm.toggled.connect(self.refresh_controls)
        self.refresh_controls()

    def is_running(self):
        return self.process.state() != QtCore.QProcess.NotRunning

    def refresh_controls(self, *_):
        running = self.is_running()
        self.start_button.setEnabled(not running and self.available() and self.confirm.isChecked())
        self.stop_button.setEnabled(running)
        self.confirm.setEnabled(not running)

    def start(self):
        if self.is_running() or not self.available() or not self.confirm.isChecked():
            return
        if not self.checker.is_file():
            self.status.setText("Checker missing")
            return
        self.cancelled = False
        self.output.clear()
        self.status.setText("Running")
        self.process.start(sys.executable, ["-u", str(self.checker)])
        self.timeout.start(600000)
        self.refresh_controls()

    def read_output(self):
        cursor = self.output.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        cursor.insertText(bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace"))
        self.output.setTextCursor(cursor)

    def cancel(self):
        self.timeout.stop()
        if self.is_running():
            self.cancelled = True
            self.process.kill()
            self.status.setText("Cancelled")
        self.refresh_controls()

    def finished(self, code, status):
        self.timeout.stop()
        self.read_output()
        if not self.cancelled:
            self.status.setText("Passed" if code == 0 and status == QtCore.QProcess.NormalExit
                                else f"Failed (exit {code})")
        self.refresh_controls()

    def failed(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.timeout.stop()
            self.status.setText(self.process.errorString())
            self.refresh_controls()

"""Explicit, bounded one-shot feedback injection into a running simulation."""
import sys
from pathlib import Path

from qt_compat import QtCore, QtGui, QtWidgets
from .ecmc_sim_fault import field_name
from .ecmc_simulation_qt import simulation_online_environment


class FaultInjectionPanel(QtWidgets.QWidget):
    def __init__(self, prefix, available, parent=None):
        super().__init__(parent)
        self.prefix, self.available = prefix, available
        self.cancelled = False
        layout = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel(
            "Simulation feedback only — localhost. Each click writes once. "
            "The plant may immediately overwrite feedback; this is not a persistent fault. "
            "Stop other local IOCs before use. Cancellation does not undo a completed write.")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QtWidgets.QFormLayout()
        self.master = QtWidgets.QSpinBox()
        self.master.setRange(0, 255)
        self.slave = QtWidgets.QSpinBox()
        self.slave.setRange(0, 65535)
        self.field = QtWidgets.QComboBox()
        self.field.addItems([f"binaryInput{i:02}" for i in range(1, 17)] + [
            f"{stem}{i:02}{suffix}" for stem, suffix in (
                ("binaryInputs", ""), ("encoderStatus", ""),
                ("positionActual", ""), ("positionActual", "_2"),
                ("driveStatus", "")) for i in (1, 2)])
        self.value = QtWidgets.QLineEdit("0")
        self.value.setPlaceholderText("Integer or hexadecimal, e.g. 0x08")
        self.target = QtWidgets.QLabel()
        self.target.setTextFormat(QtCore.Qt.PlainText)
        self.target.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        for label, widget in (("Master", self.master), ("Slave", self.slave),
                              ("Feedback field", self.field), ("Value", self.value),
                              ("Target", self.target)):
            form.addRow(label, widget)
        layout.addLayout(form)
        self.confirm = QtWidgets.QCheckBox(
            "Simulation is ready and localhost CA is isolated; inject this target and value once")
        layout.addWidget(self.confirm)
        row = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton("Inject once")
        self.stop_button = QtWidgets.QPushButton("Cancel pending injection")
        self.status = QtWidgets.QLabel("Not run")
        for widget in (self.start_button, self.stop_button, self.status):
            row.addWidget(widget)
        layout.addLayout(row)
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(2000)
        layout.addWidget(self.output)
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.setProcessEnvironment(simulation_online_environment())
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.failed)
        self.timeout = QtCore.QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.timeout.connect(lambda: self.cancel("Timed out; write may have occurred"))
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(lambda: self.cancel())
        self.confirm.toggled.connect(self.refresh_controls)
        self.master.valueChanged.connect(self.edited)
        self.slave.valueChanged.connect(self.edited)
        self.field.currentTextChanged.connect(self.edited)
        self.value.textChanged.connect(self.edited)
        self.edited()

    def is_running(self):
        return self.process.state() != QtCore.QProcess.NotRunning

    def edited(self, *_):
        self.confirm.setChecked(False)
        self.target.setText(field_name(self.prefix, self.master.value(),
                                       self.slave.value(), self.field.currentText()))
        self.refresh_controls()

    def refresh_controls(self, *_):
        running = self.is_running()
        available = self.available()
        if not available:
            self.confirm.setChecked(False)
        self.start_button.setEnabled(available and not running and self.confirm.isChecked())
        self.stop_button.setEnabled(running)
        for widget in (self.master, self.slave, self.field, self.value, self.confirm):
            widget.setEnabled(not running)

    def start(self):
        if self.is_running() or not self.available() or not self.confirm.isChecked():
            return
        try:
            value = int(self.value.text().strip(), 0)
            name = field_name(self.prefix, self.master.value(), self.slave.value(),
                              self.field.currentText())
        except ValueError as exc:
            self.status.setText("Invalid integer or target: " + str(exc))
            return
        self.cancelled = False
        self.confirm.setChecked(False)  # Every write needs a new explicit acknowledgement.
        self.output.appendPlainText(f"Inject once: {name} = {value}")
        self.status.setText("Injection pending")
        helper = Path(__file__).with_name("ecmc_sim_fault.py")
        self.process.start(sys.executable, ["-u", str(helper), self.prefix,
            str(self.master.value()), str(self.slave.value()), self.field.currentText(), str(value)])
        self.timeout.start(10000)
        self.refresh_controls()

    def read_output(self):
        cursor = self.output.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        cursor.insertText(bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace"))
        self.output.setTextCursor(cursor)

    def cancel(self, message="Cancelled; write may have occurred"):
        self.timeout.stop()
        self.confirm.setChecked(False)
        if self.is_running():
            self.cancelled = True
            self.status.setText(message)
            self.process.kill()
            # Reap the bounded helper before its console can be destroyed.
            self.process.waitForFinished(1000)
        self.refresh_controls()

    def finished(self, code, status):
        self.timeout.stop()
        self.read_output()
        if not self.cancelled:
            self.status.setText("One-shot write completed; see readback" if
                code == 0 and status == QtCore.QProcess.NormalExit else
                f"Injection failed (exit {code}); see output")
        self.refresh_controls()

    def failed(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.timeout.stop()
            self.status.setText("Could not start injection: " + self.process.errorString())
            self.refresh_controls()

    def closeEvent(self, event):
        self.cancel()
        event.accept()

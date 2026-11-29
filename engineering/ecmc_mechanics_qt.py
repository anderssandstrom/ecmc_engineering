"""Explicit host mechanical worker controls; no CA operations in the GUI."""
import hashlib
from pathlib import Path
from qt_compat import QtCore, QtWidgets
from .ecmc_simulation_qt import simulation_online_environment


class MechanicalPanel(QtWidgets.QWidget):
    def __init__(self, command, ioc_running, parent=None):
        super().__init__(parent)
        self.command = list(command)
        self.ioc_running = ioc_running
        self.checked = False
        self.checking = False
        self.checked_digest = None
        self.pending_digest = None
        self.process = QtCore.QProcess(self)
        self.process.setProcessEnvironment(simulation_online_environment())
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.started.connect(self.started)
        self.process.errorOccurred.connect(self.failed)
        layout = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel("Experimental mechanical plant. Wait for IOC startup, then "
            "check native records and explicitly start. No generic plant runs in this session. "
            "Stop other simulator processes first. Starting does not issue axis motion commands.")
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        self.check_button = QtWidgets.QPushButton("Check native records")
        self.start_button = QtWidgets.QPushButton("Start plant")
        self.stop_button = QtWidgets.QPushButton("Stop plant")
        self.status = QtWidgets.QLabel("Not checked")
        for b in (self.check_button, self.start_button, self.stop_button):
            row.addWidget(b)
        row.addWidget(self.status)
        layout.addLayout(row)
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(2000)
        layout.addWidget(self.output)
        self.check_button.clicked.connect(lambda: self.launch(True))
        self.start_button.clicked.connect(lambda: self.launch(False))
        self.stop_button.clicked.connect(self.stop)
        self.refresh()

    def running(self):
        return self.process.state() != QtCore.QProcess.NotRunning

    def refresh(self):
        available = self.ioc_running() and not self.running()
        self.check_button.setEnabled(available)
        self.start_button.setEnabled(available and self.checked)
        self.stop_button.setEnabled(self.running())

    def configuration_digest(self):
        digest = hashlib.sha256()
        for flag in ("--mechanics", "--settings"):
            if flag in self.command:
                path = Path(self.command[self.command.index(flag)+1])
                digest.update(flag.encode("ascii"))
                digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()

    def started(self):
        if not self.checking:
            self.status.setText("Plant process running — see log")

    def launch(self, check):
        if not self.ioc_running() or self.running() or (not check and not self.checked):
            return
        try:
            digest = self.configuration_digest()
        except OSError as exc:
            self.checked = False
            self.status.setText(str(exc))
            self.refresh()
            return
        if not check and digest != self.checked_digest:
            self.checked = False
            self.status.setText("Configuration changed — check again")
            self.refresh()
            return
        self.pending_digest = digest
        self.checked = False
        self.checking = check
        self.status.setText("Checking…" if check else "Starting plant…")
        args = self.command[1:] + (["--mechanics-check"] if check else [])
        self.process.start(self.command[0], args)
        self.refresh()

    def read_output(self):
        output = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        self.output.appendPlainText(output)
        if "Mechanical plant active:" in output and not self.checking:
            self.status.setText("Plant active — feedback worker ready")

    def finished(self, code, exit_status):
        self.read_output()
        self.checked = (self.checking and code == 0 and
                        exit_status == QtCore.QProcess.NormalExit and self.ioc_running())
        self.checked_digest = self.pending_digest if self.checked else None
        self.status.setText("Native records verified" if self.checked else
                            "Stopped" if code == 0 else f"Exited: {code}")
        self.refresh()

    def failed(self, error):
        self.checked = False
        self.status.setText(self.process.errorString())
        self.refresh()

    def stop(self):
        self.checked = False
        self.checking = False
        if self.running():
            self.process.terminate()
        self.refresh()

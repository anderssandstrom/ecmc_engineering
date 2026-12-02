"""Run the project's Podman simulation launcher in a Qt console."""
import codecs
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import shlex
import sys

from qt_compat import QtCore, QtGui, QtWidgets


def check_simulation_ports():
    """Advisory local check; never terminate another process."""
    import socket
    from engineering_doctor import port_available
    occupied = [label for label, kind in (("TCP", socket.SOCK_STREAM),
                                          ("UDP", socket.SOCK_DGRAM))
                if not port_available(5064, kind)]
    if occupied:
        raise ValueError("Local EPICS CA port 5064 (" + ", ".join(occupied) +
                         ") is occupied. Stop the previous simulation or inspect "
                         "Podman networking before retrying. No image build started.")


def simulation_command(startup, repository, image="ecmc-dev:local", hardware_sim=True, local_sources=True, settings=None):
    startup = Path(startup).resolve()
    launcher = Path(repository).resolve() / "ecmc_podman" / "run-sim.sh"
    if not launcher.is_file():
        raise ValueError("Simulation runtime is missing. Run git submodule update --init --recursive.")
    if not startup.is_file():
        raise ValueError("The startup file must be saved before simulation.")
    if not image.strip():
        raise ValueError("Enter a simulation image.")
    setting_args = []
    if settings:
        if not hardware_sim:
            raise ValueError("Model settings require the generic hardware plant")
        settings = Path(settings).resolve()
        from .ecmc_plant_parameters import _load
        try:
            values = _load(settings.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError("Cannot read model settings: " + str(exc)) from exc
        if not isinstance(values, dict) or any(
                not re.fullmatch(r"ec[0-9]+\.s[0-9]+(?:\.ch0[12])?", key) or not isinstance(value, dict)
                for key, value in values.items()):
            raise ValueError("Model settings must map ecN.sM or ecN.sM.ch01/02 to setting objects")
        setting_args = ["--sim-settings", str(settings)]
    return (["bash", str(launcher), "--image", image.strip(), "--container-name",
             "ecmc-engineering-simulation", "--ioc-name", "SIMIOC"]
            + (["--local-sources"] if local_sources else [])
            + (["--hardware-sim"] if hardware_sim else []) + setting_args + [str(startup)])


def mechanical_command(repository, config, settings=None):
    """Validate using the pinned CA-free schema, then build a host worker command."""
    root = Path(repository).resolve()
    simulator = root / "ecmccfg" / "tools" / "simulation"
    schema = simulator / "mechanics" / "config.py"
    if not schema.is_file() or not (simulator / "ioc.py").is_file():
        raise ValueError("Mechanical simulator missing; update the ecmccfg submodule.")
    config = Path(config).resolve()
    # Load the pure schema under a private module name; no CA or project imports.
    spec = importlib.util.spec_from_file_location("_studio_mechanics_schema", schema)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        parsed = module.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Invalid mechanical configuration: " + str(exc)) from exc
    finally:
        sys.modules.pop(spec.name, None)
    if any(axis["target"]["master"] != 0 for axis in parsed.axes.values()):
        raise ValueError("Studio mechanical simulation currently requires master 0.")
    command = [sys.executable, "-u", str(simulator / "ioc.py"),
               "--prefix", "SIMIOC:SIM:", "--mechanics", str(config)]
    if settings:
        settings = Path(settings).resolve()
        from .ecmc_plant_parameters import _load
        try:
            values = _load(settings.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("Invalid native settings: " + str(exc)) from exc
        if not isinstance(values, dict) or any(
                not re.fullmatch(r"ec[0-9]+\.s[0-9]+(?:\.ch0[12])?", key)
                or not isinstance(value, dict) for key, value in values.items()):
            raise ValueError("Invalid per-slave native settings.")
        command += ["--settings", str(settings)]
    return command


def project_simulation_launcher(startup):
    """Find a launcher following the standard project simulation layout."""
    launcher = Path(startup).resolve().parent / "simulation" / "run.py"
    return launcher if launcher.is_file() else None


def project_simulation_ioc_name(startup):
    """Read the optional IOC name used by a project-owned simulation."""
    return project_simulation_config(startup).get("ioc_name")


def project_simulation_config(startup):
    """Read and validate optional project simulation capabilities."""
    config = Path(startup).resolve().parent / "simulation" / "config.json"
    if not config.is_file():
        return {}
    try:
        values = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, AttributeError) as exc:
        raise ValueError("Invalid simulation/config.json: " + str(exc))
    if not isinstance(values, dict):
        raise ValueError("simulation/config.json must contain a JSON object.")
    name = str(values.get("ioc_name", "")).strip()
    if name and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", name):
        raise ValueError("simulation/config.json contains an invalid ioc_name.")
    ioc_shell = values.get("ioc_shell", False)
    if not isinstance(ioc_shell, bool):
        raise ValueError("simulation/config.json ioc_shell must be true or false.")
    return {"ioc_name": name or None, "ioc_shell": ioc_shell}


def project_simulation_command(startup, repository, image="ecmc-dev:local", local_sources=True):
    """Build the command for a project-owned IOC and plant simulation."""
    launcher = project_simulation_launcher(startup)
    if launcher is None:
        return None
    if not image.strip():
        raise ValueError("Enter a simulation image.")
    command = [sys.executable, "-u", str(launcher), "--engineering",
               str(Path(repository).resolve()), "--image", image.strip()]
    if local_sources:
        command.append("--local-sources")
    return command


def project_plant_inventory(launcher):
    """Inspect the standard plant layout without importing project code."""
    root = Path(launcher).parent
    roles = (("run.py", "Launcher"), ("config.json", "IOC connection metadata"),
             ("prepare.py", "Configuration staging"), ("plant.py", "Coupled plant"),
             ("check.py", "Acceptance checks"), ("README.md", "Model documentation"))
    return [(name, role, (root / name).is_file()) for name, role in roles]


class SimulationOptionsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, project_launcher=None, project_ioc_name=None, compatibility=None):
        super().__init__(parent)
        self.has_project_launcher = project_launcher is not None
        self.setWindowTitle("Start simulation")
        layout = QtWidgets.QFormLayout(self)
        self.image = QtWidgets.QLineEdit("ecmc-dev:local")
        layout.addRow("Container image", self.image)
        ioc_label = project_ioc_name or "SIMIOC"
        self.project_ioc_name = project_ioc_name
        self.ioc_name_label = QtWidgets.QLabel(ioc_label)
        layout.addRow("IOC name", self.ioc_name_label)
        self.local_sources = QtWidgets.QCheckBox("Use local ecmc, ecmccfg and ecmccomp submodules")
        self.local_sources.setChecked(False)
        layout.addRow(self.local_sources)
        self.plant_source = QtWidgets.QComboBox()
        self.plant_source.addItem("No simulation plant", "none")
        self.plant_source.addItem("Generic hardware simulation", "generic")
        if project_launcher is not None:
            self.plant_source.addItem("Project plant (simulation/run.py)", "project")
            self.plant_source.setCurrentIndex(2)
        else:
            self.plant_source.setCurrentIndex(1)
        self.plant_source.addItem("Mechanical plant (experimental)", "mechanical")
        layout.addRow("Simulation plant", self.plant_source)
        self.plant_source.currentIndexChanged.connect(self.update_ioc_name)
        self.model_settings = QtWidgets.QLineEdit()
        self.model_settings.setPlaceholderText("Optional existing per-slave model JSON")
        settings_row = QtWidgets.QHBoxLayout()
        settings_row.addWidget(self.model_settings)
        self.settings_browse = QtWidgets.QPushButton("Browse…")
        settings_row.addWidget(self.settings_browse)
        layout.addRow("Native plant settings", settings_row)
        self.mechanics_config = QtWidgets.QLineEdit()
        self.mechanics_config.setPlaceholderText("Mechanical schema v1 JSON")
        mech_row = QtWidgets.QHBoxLayout()
        mech_row.addWidget(self.mechanics_config)
        self.mechanics_browse = QtWidgets.QPushButton("Browse…")
        mech_row.addWidget(self.mechanics_browse)
        layout.addRow("Mechanical configuration", mech_row)
        def browse_mechanics():
            name, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select mechanical configuration", "", "JSON (*.json)")
            if name:
                self.mechanics_config.setText(name)
        self.mechanics_browse.clicked.connect(browse_mechanics)
        def browse_settings():
            name, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select model settings", "", "JSON (*.json)")
            if name:
                self.model_settings.setText(name)
        self.settings_browse.clicked.connect(browse_settings)
        def refresh_settings(*_):
            mechanical = self.uses_mechanical_plant()
            self.model_settings.setEnabled(self.uses_generic_plant() or mechanical)
            self.settings_browse.setEnabled(self.uses_generic_plant() or mechanical)
            self.mechanics_config.setEnabled(mechanical)
            self.mechanics_browse.setEnabled(mechanical)
            self.local_sources.setEnabled(True)
        self.plant_source.currentIndexChanged.connect(refresh_settings)
        refresh_settings()
        if project_launcher is not None:
            detected = QtWidgets.QLabel(
                "Project simulation detected: {}\nThe project launcher will start the IOC and coupled plant."
                .format(project_launcher))
            detected.setWordWrap(True)
            layout.addRow(detected)
            self.plant_inventory = QtWidgets.QTreeWidget()
            self.plant_inventory.setRootIsDecorated(False)
            self.plant_inventory.setHeaderLabels(["Project plant file", "Purpose", "Status"])
            for filename, role, present in project_plant_inventory(project_launcher):
                QtWidgets.QTreeWidgetItem(self.plant_inventory, [
                    filename, role, "Present" if present else "Optional — absent"])
            self.plant_inventory.setMaximumHeight(170)
            self.plant_inventory.resizeColumnToContents(0)
            self.plant_inventory.resizeColumnToContents(1)
            layout.addRow(self.plant_inventory)
            self.plant_source.currentIndexChanged.connect(
                lambda *_: self.plant_inventory.setVisible(self.uses_project_plant()))
            self.plant_inventory.setVisible(self.uses_project_plant())
        self.compatibility = QtWidgets.QTreeWidget()
        self.compatibility.setRootIsDecorated(False)
        self.compatibility.setHeaderLabels(["Slave", "Hardware", "Coverage", "Review before launch"])
        rows = compatibility or []
        for row in rows:
            QtWidgets.QTreeWidgetItem(self.compatibility, list(row))
        self.compatibility.setMaximumHeight(180)
        for column in range(3):
            self.compatibility.resizeColumnToContents(column)
        layout.addRow("Offline model preflight", self.compatibility)
        explanation = QtWidgets.QLabel(
            "Coverage describes the generic plant only, not full hardware emulation. "
            "Project plants need their own validation. Verify image versions and native records at runtime."
            if rows else "No slave declarations found. Coverage is unknown; inspect included configuration before launch.")
        explanation.setWordWrap(True)
        layout.addRow(explanation)
        self.review = QtWidgets.QCheckBox("I have reviewed the model coverage limitations")
        self.needs_review = any(row[2] in ("Deferred", "Unknown", "Unsupported") for row in rows)
        self.review.setVisible(self.needs_review)
        layout.addRow(self.review)
        hint = QtWidgets.QLabel(
            "A prebuilt image is selected by default. Enabling local sources may take several minutes "
            "while modules are compiled. Unchanged sources reuse the cached image.")
        hint.setWordWrap(True)
        layout.addRow(hint)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Start")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        def refresh_start(*_):
            buttons.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(
                bool(self.image.text().strip()) and (not self.needs_review or self.review.isChecked())
                and (not self.uses_mechanical_plant() or bool(self.mechanics_config.text().strip())))
        self.plant_source.currentIndexChanged.connect(refresh_start)
        self.mechanics_config.textChanged.connect(refresh_start)
        self.image.textChanged.connect(refresh_start)
        self.review.toggled.connect(refresh_start)
        refresh_start()
        layout.addRow(buttons)

    def uses_project_plant(self):
        return self.has_project_launcher and self.plant_source.currentData() == "project"

    def uses_mechanical_plant(self):
        return self.plant_source.currentData() == "mechanical"

    def uses_generic_plant(self):
        return self.plant_source.currentData() == "generic"

    def update_ioc_name(self, *_):
        self.ioc_name_label.setText(
            self.project_ioc_name if self.uses_project_plant() else "SIMIOC")


def simulation_online_environment():
    environment = QtCore.QProcessEnvironment.systemEnvironment()
    environment.insert("ECMC_ONLINE_SESSION", "simulation")
    environment.insert("EPICS_CA_AUTO_ADDR_LIST", "NO")
    environment.insert("EPICS_CA_ADDR_LIST", "127.0.0.1")
    environment.insert("EPICS_CA_SERVER_PORT", "5064")
    environment.insert("EPICS_CA_REPEATER_PORT", "5065")
    environment.remove("EPICS_CA_NAME_SERVERS")
    environment.remove("ETHERCAT_HOST")
    return environment


class SimulationConsole(QtWidgets.QWidget):
    def __init__(self, command, working_directory, parent=None,
                 stop_with_interrupt=False, ioc_name="SIMIOC", ioc_shell=True, mechanical=None):
        super().__init__(parent)
        self.command = list(command)
        self.working_directory = str(working_directory)
        self.stop_requested = False
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.pending_escape = ""
        self.stop_with_interrupt = stop_with_interrupt
        self.ioc_name = ioc_name
        self.ioc_shell = ioc_shell
        self.mechanical = None
        self._ioc_stop_pending = False
        self._shutdown_stage = 0
        self._shutdown_forced = False
        self._shutdown_timer = QtCore.QTimer(self)
        self._shutdown_timer.setSingleShot(True)
        self._shutdown_timer.timeout.connect(self._escalate_shutdown)
        self._cleanup = QtCore.QProcess(self)
        self._cleanup.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._cleanup.readyReadStandardOutput.connect(self._cleanup_output)
        self._cleanup.errorOccurred.connect(lambda *_: self.append_output("\nContainer cleanup: "+self._cleanup.errorString()+"\n"))
        self._container_name = (self.command[self.command.index("--container-name")+1]
                                if not stop_with_interrupt and "--container-name" in self.command else None)
        self._ioc_ready = False
        self._readiness_tail = ""
        layout = QtWidgets.QVBoxLayout(self)
        self.launch_header = QtWidgets.QFrame()
        self.launch_header.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.launch_header.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        header_layout = QtWidgets.QVBoxLayout(self.launch_header)
        image = self.command[self.command.index("--image") + 1] if "--image" in self.command else "custom launcher"
        models = "enabled" if "--hardware-sim" in self.command else "disabled"
        if stop_with_interrupt:
            title_text = f"Project simulation — {image} — coupled plant"
        else:
            title_text = f"Simulation: SIMIOC — {image} — Python hardware models {models}"
        self.launch_title = QtWidgets.QLabel(title_text)
        header_layout.addWidget(self.launch_title)
        command_text = shlex.join(self.command)
        self.command_display = QtWidgets.QLineEdit(command_text)
        self.command_display.setReadOnly(True)
        self.command_display.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.command_display.setToolTip(command_text)
        self.command_display.setCursorPosition(0)
        header_layout.addWidget(self.command_display)
        self.status = QtWidgets.QLabel("Ready")
        status_row = QtWidgets.QHBoxLayout()
        status_row.addWidget(self.status,1)
        self.force_button = QtWidgets.QPushButton("Force Stop")
        self.force_button.setEnabled(False)
        self.force_button.clicked.connect(self._force_stop)
        status_row.addWidget(self.force_button)
        header_layout.addLayout(status_row)
        self.plant_status = QtWidgets.QLabel("Mechanical plant: waiting for IOC initialization")
        self.plant_status.setVisible(bool(mechanical))
        header_layout.addWidget(self.plant_status)
        self.launch_header.setFixedHeight(self.launch_header.sizeHint().height())
        layout.addWidget(self.launch_header)
        self.console_tabs = QtWidgets.QTabWidget()
        ioc_page = QtWidgets.QWidget()
        ioc_layout = QtWidgets.QVBoxLayout(ioc_page)
        ioc_layout.setContentsMargins(0, 0, 0, 0)
        output_title = ("Project launcher — IOC and plant output" if stop_with_interrupt
                        else "IOC shell — output and simulation logs")
        ioc_layout.addWidget(QtWidgets.QLabel(output_title))
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.output.setMaximumBlockCount(10000)
        ioc_layout.addWidget(self.output, 1)
        row = QtWidgets.QHBoxLayout()
        self.input = QtWidgets.QLineEdit()
        self.input.setPlaceholderText("IOC shell command (for example: dbl) — press Enter to send")
        self.input.setAccessibleName("IOC shell command")
        self.input.setVisible(ioc_shell)
        self.input.returnPressed.connect(self.send_command)
        self.send_button = QtWidgets.QPushButton("Send")
        self.send_button.clicked.connect(self.send_command)
        self.send_button.setVisible(ioc_shell)
        self.stop_button = QtWidgets.QPushButton("Stop Simulation")
        self.stop_button.clicked.connect(self.request_stop)
        self.online_button = QtWidgets.QPushButton("Open Online Tools")
        self.online_button.clicked.connect(self.open_online_tools)
        self.online_button.setVisible(bool(ioc_name))
        row.addWidget(self.input, 1)
        row.addWidget(self.send_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.online_button)
        ioc_layout.addLayout(row)
        self.console_tabs.addTab(ioc_page, "Launcher output" if stop_with_interrupt else "IOC shell")
        self.terminal = None
        if not stop_with_interrupt:
            self.terminal = ContainerTerminal("ecmc-engineering-simulation", self)
            self.console_tabs.addTab(self.terminal, "Terminal")
        if self.console_tabs.count() == 1:
            self.console_tabs.tabBar().hide()
        layout.addWidget(self.console_tabs, 1)
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.setWorkingDirectory(self.working_directory)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.started.connect(self.started)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.failed)
        self.acceptance = None
        checker = Path(self.working_directory) / "simulation" / "check.py"
        if stop_with_interrupt and ioc_name and checker.is_file():
            from .ecmc_project_acceptance_qt import AcceptancePanel
            self.acceptance = AcceptancePanel(checker, ioc_name,
                                              lambda: self.is_running() and not self.stop_requested)
            self.console_tabs.addTab(self.acceptance, "Acceptance checks")
            self.console_tabs.tabBar().show()
        self.fault_injection = None
        if mechanical:
            from .ecmc_mechanics_qt import MechanicalPanel
            self.mechanical = MechanicalPanel(mechanical,
                lambda: self._ioc_ready and self.process.state() == QtCore.QProcess.Running and not self.stop_requested)
            self.mechanical.status_changed.connect(self.update_plant_status)
            self.mechanical.ready_changed.connect(lambda _: self.set_controls(self.process.state() == QtCore.QProcess.Running))
            self.mechanical.process.finished.connect(self._mechanical_finished)
            self.mechanical.process.errorOccurred.connect(lambda *_: self._mechanical_finished())
            self.console_tabs.addTab(self.mechanical, "Mechanical plant")
            self.console_tabs.tabBar().show()
        if ioc_name and not mechanical:
            from .ecmc_sim_fault_qt import FaultInjectionPanel
            self.fault_injection = FaultInjectionPanel(ioc_name,
                lambda: self.process.state() == QtCore.QProcess.Running and not self.stop_requested)
            self.console_tabs.addTab(self.fault_injection, "Fault injection")
            self.console_tabs.tabBar().show()
        self.set_controls(False)

    def update_plant_status(self, message):
        self.plant_status.setText("Mechanical plant: " + message)
        if "failed" in message.lower():
            self.console_tabs.setCurrentWidget(self.mechanical)
        self.set_controls(self.process.state() == QtCore.QProcess.Running)

    def is_running(self):
        return (self.process.state() != QtCore.QProcess.NotRunning or
                (self.mechanical is not None and self.mechanical.running()))

    def set_controls(self, running):
        self.input.setEnabled(running and not self.stop_requested)
        self.send_button.setEnabled(running and not self.stop_requested)
        self.stop_button.setEnabled(running and not self.stop_requested)
        self.force_button.setEnabled(self.stop_requested and self.is_running())
        # Diagnostics must remain accessible even if the simulated plant fails.
        self.online_button.setEnabled(running and not self.stop_requested)
        if self.acceptance is not None:
            self.acceptance.refresh_controls()
        if self.fault_injection is not None:
            self.fault_injection.refresh_controls()
        if self.mechanical is not None:
            self.mechanical.refresh()

    def open_online_tools(self):
        launcher = Path(__file__).resolve().parents[1] / "ecmc_cfg_tool" / "start_ioc.sh"
        if not launcher.is_file():
            self.append_output("\nOnline tools are missing. Run git submodule update --init --recursive.\n")
            return
        process = QtCore.QProcess()
        process.setProgram("bash")
        process.setArguments([str(launcher), self.ioc_name])
        process.setWorkingDirectory(str(launcher.parent))
        process.setProcessEnvironment(simulation_online_environment())
        result = process.startDetached()
        started = result[0] if isinstance(result, tuple) else result
        if started:
            self.append_output("\nLaunched IOC navigator for {} on localhost.\n".format(self.ioc_name))
        else:
            self.append_output("\nCould not launch online tools: " + process.errorString() + "\n")

    def start(self):
        if self.is_running():
            return
        self.stop_requested = False
        self._shutdown_stage = 0
        self._shutdown_forced = False
        self._shutdown_timer.stop()
        self.decoder.reset()
        self.pending_escape = ""
        self._ioc_ready = False
        self._readiness_tail = ""
        if self.mechanical is not None:
            self.plant_status.setText("Mechanical plant: waiting for IOC initialization")
        self.status.setText("Starting simulation…")
        self.process.start(self.command[0], self.command[1:])

    def started(self):
        self.status.setText("Launcher running — see output for IOC startup status")
        if self.stop_requested:
            self.stop_requested = False
            self.request_stop()
        else:
            self.set_controls(True)

    def append_output(self, text):
        cursor = self.output.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        cursor.insertText(text)
        self.output.setTextCursor(cursor)
        self.output.ensureCursorVisible()

    def read_output(self):
        self.append_process_output(self.decoder.decode(bytes(self.process.readAllStandardOutput())))

    def append_process_output(self, text, final=False):
        """Remove ANSI CSI formatting, including sequences split across reads."""
        text = self.pending_escape + text
        self.pending_escape = ""
        incomplete = re.search(r"\x1b(?:\[[0-?]*[ -/]*)?$", text)
        if incomplete:
            if not final:
                self.pending_escape = incomplete.group()
            text = text[:incomplete.start()]
        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
        self.append_output(text)
        if self.mechanical is not None and not self._ioc_ready and not self.stop_requested and not final:
            combined = self._readiness_tail + text
            self._readiness_tail = combined[-128:]
            if "All initialization complete" in combined:
                self._ioc_ready = True
                self.mechanical.start_automatically()

    def send_command(self):
        command = self.input.text().strip()
        if command and self.process.state() == QtCore.QProcess.Running and not self.stop_requested:
            self.process.write((command + "\n").encode("utf-8"))
            self.append_output("\n> " + command + "\n")
            self.input.clear()

    def request_stop(self):
        if not self.is_running() or self.stop_requested:
            return
        self.stop_requested = True
        self._shutdown_stage = 0
        self._shutdown_timer.start(5000)
        if self.mechanical is not None and self.mechanical.running():
            self._ioc_stop_pending = True
            self.set_controls(False)
            self.status.setText("Stopping mechanical plant before IOC…")
            self.mechanical.stop()
            return
        self._stop_ioc_process()

    def _mechanical_finished(self, *_):
        if self._ioc_stop_pending and not self.mechanical.running():
            self._ioc_stop_pending = False
            self._stop_ioc_process()

    def _stop_ioc_process(self):
        if self.acceptance is not None:
            self.acceptance.cancel()
        if self.fault_injection is not None:
            self.fault_injection.cancel()
        if self.process.state() == QtCore.QProcess.Running and self.stop_with_interrupt:
            try:
                os.kill(self.process.processId(), signal.SIGINT)
            except (OSError, TypeError, ValueError):
                self.process.terminate()
        elif self.process.state() == QtCore.QProcess.Running:
            self.process.write(b"exit\n")
            self.process.closeWriteChannel()
        self.set_controls(False)
        self.status.setText("Stopping simulation — waiting for the IOC and hardware models to exit…")
        self._shutdown_timer.start(5000)

    def _cleanup_output(self):
        self.append_output(bytes(self._cleanup.readAllStandardOutput()).decode("utf-8","replace"))

    def _container_action(self, args):
        if self._container_name is None:
            return
        if self._cleanup.state() != QtCore.QProcess.NotRunning:
            self._cleanup.kill()
            return # Never block the GUI waiting for a stuck Podman client.
        self._cleanup.start("podman", args+[self._container_name])

    def _force_stop(self):
        if not self.stop_requested or not self.is_running():
            return
        self._shutdown_timer.stop()
        self._shutdown_stage=max(1,self._shutdown_stage)
        self._escalate_shutdown()

    def _escalate_shutdown(self):
        if not self.stop_requested or not self.is_running():
            return
        self._shutdown_forced=True
        if self.mechanical is not None and self.mechanical.running():
            self.status.setText("Mechanical plant did not exit — terminating plant process…")
            self.mechanical.process.kill()
            self._shutdown_timer.start(5000)
            return
        self._ioc_stop_pending=False
        stage=self._shutdown_stage
        self._shutdown_stage+=1
        if stage==0:
            self.status.setText("IOC shutdown timed out — requesting container stop…")
            self._container_action(["stop","--time","3"])
            if not self._container_name: self.process.terminate()
        elif stage==1:
            self.status.setText("Container stop timed out — forcing termination…")
            self._container_action(["kill"])
            if not self._container_name: self.process.kill()
        elif stage==2:
            self.status.setText("Launcher still running — terminating local launcher…")
            self.process.kill()
        else:
            if self._cleanup.state()!=QtCore.QProcess.NotRunning: self._cleanup.kill()
            self.status.setText("Shutdown incomplete — inspect Podman; Force Stop to retry")
            self._shutdown_stage=1
            self.force_button.setEnabled(True)
            return
        self._shutdown_timer.start(5000)

    def finished(self, code, exit_status):
        self._shutdown_timer.stop()
        if self._cleanup.state()!=QtCore.QProcess.NotRunning: self._cleanup.kill()
        self.read_output()
        self._ioc_ready = False
        if self.mechanical is not None:
            self.mechanical.stop()
        if self.acceptance is not None:
            self.acceptance.cancel()
        if self.fault_injection is not None:
            self.fault_injection.cancel()
        self.append_process_output(self.decoder.decode(b"", final=True), final=True)
        self.set_controls(False)
        if self.terminal is not None:
            self.terminal.disconnect_terminal()
        if self._shutdown_forced:
            self.status.setText("Launcher stopped after escalation — verify container status in Podman")
        elif exit_status == QtCore.QProcess.NormalExit and code == 0:
            self.status.setText("Simulation stopped")
        else:
            self.status.setText("Simulation exited with error {} — see output".format(code))

    def failed(self, error):
        self.append_output("\nLauncher error: " + self.process.errorString() + "\n")
        if error == QtCore.QProcess.FailedToStart:
            self.set_controls(False)
            self.status.setText("Could not start simulation")

    def closeEvent(self, event):
        if self.is_running():
            self.request_stop()
            event.ignore()
        else:
            event.accept()


class ContainerTerminal(QtWidgets.QWidget):
    """A simple command shell in the running simulation container."""
    def __init__(self, container_name, parent=None):
        super().__init__(parent)
        self.container_name = container_name
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.note = QtWidgets.QLabel(
            "Connect after the simulation container has started. During the first build, wait for module compilation to finish.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.output.setMaximumBlockCount(10000)
        layout.addWidget(self.output, 1)
        row = QtWidgets.QHBoxLayout()
        self.input = QtWidgets.QLineEdit()
        self.input.setPlaceholderText("Shell command — press Enter to send")
        self.input.returnPressed.connect(self.send_command)
        self.connect_button = QtWidgets.QPushButton("Connect Terminal")
        self.connect_button.clicked.connect(self.connect_terminal)
        row.addWidget(self.input, 1)
        row.addWidget(self.connect_button)
        layout.addLayout(row)
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.started.connect(lambda: self.set_connected(True))
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.failed)
        self.set_connected(False)

    def set_connected(self, connected):
        self.input.setEnabled(connected)
        self.connect_button.setText("Disconnect" if connected else "Connect Terminal")

    def append_output(self, text):
        cursor = self.output.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        cursor.insertText(text)
        self.output.setTextCursor(cursor)
        self.output.ensureCursorVisible()

    def connect_terminal(self):
        if self.process.state() != QtCore.QProcess.NotRunning:
            self.disconnect_terminal()
            return
        self.append_output("Connecting to the simulation container...\n")
        self.process.start("podman", ["exec", "-i", self.container_name,
                                      "/bin/bash", "--noprofile", "--norc"])

    def disconnect_terminal(self):
        if self.process.state() != QtCore.QProcess.NotRunning:
            self.process.write(b"exit\n")
            self.process.closeWriteChannel()

    def send_command(self):
        command = self.input.text().strip()
        if command and self.process.state() == QtCore.QProcess.Running:
            self.process.write((command + "\n").encode("utf-8"))
            self.append_output("$ " + command + "\n")
            self.input.clear()

    def read_output(self):
        self.append_output(bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace"))

    def finished(self, code, _exit_status):
        self.read_output()
        self.set_connected(False)
        if code:
            self.append_output(
                "Terminal could not connect or exited. Wait until the IOC container is running, then try again.\n")

    def failed(self, _error):
        self.append_output("Could not start terminal: " + self.process.errorString() + "\n")
        self.set_connected(False)

"""Guided commissioning: navigation and manual review, never automatic motion."""
from qt_compat import QtCore, QtWidgets
from .ecmc_commissioning_report import render_report

STEPS = (
    ("Configuration", "Validate project; review scaling, limits and axis parameters.", "config", "Axis Config"),
    ("Hardware", "Verify EtherCAT operational state, drive, encoder and limit inputs.", "hardware", "IOC Navigator"),
    ("Initial motion", "Verify safe travel, direction, scaling, limits and homing manually.", "motion", "Motion"),
    ("Controller tuning", "Measure response and evaluate controller parameters.", "tune", "Controller"),
    ("Positioning performance", "Measure accuracy and repeatability where appropriate.", "measure", "ISO230"),
)


class CommissioningPanel(QtWidgets.QWidget):
    def __init__(self, prefix, axis_id, title, launch, parent=None, diagnostics=None):
        super().__init__(parent)
        self.prefix, self.axis_id = prefix, axis_id
        self.axis_title = title
        self.observations = []
        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QLabel(f"Commissioning: {title} — {prefix}, axis {axis_id}")
        header.setTextFormat(QtCore.Qt.PlainText)
        header.setWordWrap(True)
        layout.addWidget(header)
        note = QtWidgets.QLabel("Manual checklist. Opening a tool does not verify a step. No automatic movement or writes.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.progress = QtWidgets.QLabel()
        layout.addWidget(self.progress)
        validate = QtWidgets.QPushButton("Validate offline project")
        validate.clicked.connect(lambda: launch("validate"))
        layout.addWidget(validate)
        self.checks = []
        for title, description, tool, button_text in STEPS:
            group = QtWidgets.QGroupBox(title)
            row = QtWidgets.QHBoxLayout(group)
            check = QtWidgets.QCheckBox("Reviewed")
            detail = QtWidgets.QLabel(description)
            detail.setWordWrap(True)
            button = QtWidgets.QPushButton(button_text)
            button.clicked.connect(lambda checked=False, name=tool: launch(name))
            row.addWidget(check)
            row.addWidget(detail, 1)
            row.addWidget(button)
            self.checks.append(check)
            check.toggled.connect(self.update_progress)
            layout.addWidget(group)
        guidance = QtWidgets.QToolBox()
        for name, tasks in (
            ("Tuning workflow", (
                "Check scaling, feedback sign, limits and safe test travel.",
                "Record baseline controller gains and following error.",
                "Choose a bounded excitation in Controller; inspect response and stability.",
                "Review candidate gains before applying them in the existing tool.",
                "Repeat the baseline measurement and compare response; retain rollback values.")),
            ("ISO230 workflow", (
                "Confirm reference instrument, units, alignment and usable travel.",
                "Select measurement positions, repetitions and direction sequence.",
                "Check settling and reference acquisition before running the test.",
                "Review directional results, reversal error and repeatability.",
                "Export the ISO230 report and record measurement conditions.")),
        ):
            page = QtWidgets.QWidget()
            page_layout = QtWidgets.QVBoxLayout(page)
            for task in tasks:
                label = QtWidgets.QLabel(task)
                label.setWordWrap(True)
                page_layout.addWidget(label)
            guidance.addItem(page, name)
        guidance.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        layout.addWidget(guidance)
        if diagnostics:
            refresh = QtWidgets.QPushButton("Review cached IOC diagnostics")
            output = QtWidgets.QPlainTextEdit()
            output.setReadOnly(True)
            output.setMaximumHeight(160)
            output.setPlainText("Open IOC Navigator, inspect the relevant rows, then return here to review cached observations.")
            def review():
                self.observations = list(diagnostics())
                output.setPlainText("\n".join(self.observations))
            refresh.clicked.connect(review)
            layout.addWidget(refresh)
            layout.addWidget(output)
        self.notes = QtWidgets.QPlainTextEdit()
        self.notes.setPlaceholderText("Record baseline gains, measurement results, report references and outstanding issues…")
        self.notes.setMaximumHeight(100)
        layout.addWidget(self.notes)
        report = QtWidgets.QPushButton("Export commissioning summary…")
        report.clicked.connect(self.export_report)
        layout.addWidget(report)
        layout.addStretch()
        self.update_progress()

    def export_report(self):
        from pathlib import Path
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export commissioning summary", "commissioning.md", "Markdown (*.md)")
        if not path:
            return
        try:
            Path(path).write_text(render_report(
                self.prefix, self.axis_id, self.axis_title,
                [(step[0], check.isChecked()) for step, check in zip(STEPS, self.checks)],
                self.observations, self.notes.toPlainText()), encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Export failed", str(exc))

    def update_progress(self, *_):
        self.progress.setText(f"{sum(c.isChecked() for c in self.checks)} / {len(self.checks)} manually reviewed")

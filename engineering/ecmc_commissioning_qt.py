"""Guided commissioning: navigation and manual review, never automatic motion."""
from qt_compat import QtCore, QtWidgets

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
        if diagnostics:
            refresh = QtWidgets.QPushButton("Review cached IOC diagnostics")
            output = QtWidgets.QPlainTextEdit()
            output.setReadOnly(True)
            output.setMaximumHeight(160)
            output.setPlainText("Open IOC Navigator, inspect the relevant rows, then return here to review cached observations.")
            def review():
                output.setPlainText("\n".join(diagnostics()))
            refresh.clicked.connect(review)
            layout.addWidget(refresh)
            layout.addWidget(output)
        layout.addStretch()
        self.update_progress()

    def update_progress(self, *_):
        self.progress.setText(f"{sum(c.isChecked() for c in self.checks)} / {len(self.checks)} manually reviewed")

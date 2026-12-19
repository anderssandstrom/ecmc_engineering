#!/usr/bin/env python3
"""Qt project workspace, sharing the existing startup parser and validator."""
import argparse
import os
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parents[1] / "ecmc_cfg_tool"
sys.path.insert(0, str(TOOLS))
from qt_compat import QtCore, QtGui, QtWidgets
from . import ecmc_project_backend as core
from .ecmc_project_compare import compare_inventory, compare_startup_parameters
from .ecmc_object_editor_qt import ObjectEditingMixin, OBJECT_ROLE, ROW_ROLE
from .ecmc_ioc_project import create_ioc_project, parameters_path
from .ecmc_simulation_qt import (SimulationConsole, SimulationOptionsDialog,
                                 project_simulation_command, project_simulation_config,
                                 project_simulation_launcher,
                                 simulation_command)


class ProjectSyntaxHighlighter(QtGui.QSyntaxHighlighter):
    """Display-only highlighting; never rewrites project text."""
    def __init__(self, document, palette):
        super().__init__(document)
        self.yaml = False
        dark = palette.color(QtGui.QPalette.Base).lightness() < 128
        colors = ("#83c5ff", "#e8b974", "#93cfa0", "#bcacf7") if dark else (
            "#175e9b", "#9a5700", "#287b42", "#7651a8")
        self.rules = []
        import re
        for pattern, color in zip((
                r"^\\s*(?:require\\b|epicsEnvSet\\b|\\w+\\.cmd\\b)|\\b[A-Za-z_][\\w.-]*(?=\\s*[:=])",
                r"\\$\\{[^}]*\\}|\\$\\([^)]*\\)",
                r"(?<![\\w.])[+-]?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?(?![\\w.])|\\b(?:true|false|null)\\b",
                r"""(?:"[^"]*"|'[^']*')"""), colors):
            fmt = QtGui.QTextCharFormat()
            fmt.setForeground(QtGui.QColor(color))
            self.rules.append((re.compile(pattern), fmt))
        self.comment = QtGui.QTextCharFormat()
        self.comment.setForeground(QtGui.QColor("#829486" if dark else "#718078"))

    def highlightBlock(self, text):
        import re
        for pattern, fmt in self.rules:
            for match in pattern.finditer(text):
                start = len(text[:match.start()].encode("utf-16-le")) // 2
                length = len(match.group().encode("utf-16-le")) // 2
                self.setFormat(start, length, fmt)
        # Hash characters inside quoted strings are not comments.
        quote = None
        escaped = False
        for index, char in enumerate(text):
            if escaped:
                escaped = False
            elif char == "\\\\" and quote == '"':
                escaped = True
            elif quote:
                if char == quote:
                    quote = None
            elif char in ("'", '"'):
                quote = char
            elif char == "#" and (index == 0 or text[index-1].isspace()):
                start = len(text[:index].encode("utf-16-le")) // 2
                length = len(text[index:].encode("utf-16-le")) // 2
                self.setFormat(start, length, self.comment)
                break


class EngineeringWindow(ObjectEditingMixin, QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.startup = None
        self.current = None
        self.buffers = {}
        self.saved = {}
        self.model = None
        self.copied_objects = ""
        self.object_items = {}
        self.undo_objects, self.redo_objects = [], []
        self.online_prefix = "IOC:ECMC"
        self.online_host = ""
        self.simulation_console = None
        self.inventory = core._build_repository_inventory(core._find_ecmccfg_root())
        self.setWindowTitle("ecmc Engineering Studio — Qt preview")
        self.resize(1250, 850)
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        project = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(project)
        self.tabs.addTab(project, "Project")
        self.session_label = QtWidgets.QLabel("OFFLINE — project editor")
        self.session_label.setTextFormat(QtCore.Qt.PlainText)
        self.statusBar().addPermanentWidget(self.session_label)
        self.tabs.currentChanged.connect(self.update_session_label)
        toolbar = QtWidgets.QHBoxLayout()
        new_button = QtWidgets.QToolButton()
        new_button.setText("New IOC Project…")
        new_button.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        new_button.clicked.connect(self.new_project)
        new_menu = QtWidgets.QMenu(new_button)
        new_menu.addAction("New IOC Project…", self.new_project)
        new_menu.addAction("New Startup File…", self.new_startup_file)
        new_button.setMenu(new_menu)
        toolbar.addWidget(new_button)
        open_button = QtWidgets.QToolButton()
        open_button.setText("Open Project…")
        open_button.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
        open_button.clicked.connect(self.open_project_dialog)
        open_menu = QtWidgets.QMenu(open_button)
        open_menu.addAction("Open Project Directory…", self.open_project_dialog)
        open_menu.addAction("Open Startup File…", self.open_dialog)
        open_button.setMenu(open_menu)
        toolbar.addWidget(open_button)
        for label, callback in [("Save All", self.save_all), ("Validate", self.validate), ("Deployment review…", self.review_deployment)]:
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            toolbar.addWidget(button)
        add = QtWidgets.QToolButton()
        add.setText("Add")
        add.setMinimumWidth(70)
        add.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(add)
        self.populate_add_menu(menu)
        add.setMenu(menu)
        toolbar.addWidget(add)
        overview = QtWidgets.QPushButton("Overview")
        overview.clicked.connect(self.open_project_overview)
        toolbar.addWidget(overview)
        toolbar.addStretch()
        simulate = QtWidgets.QPushButton("Simulate")
        simulate.setToolTip("Choose simulation options and run the current project as SIMIOC")
        simulate.clicked.connect(self.simulate_project)
        toolbar.addWidget(simulate)
        virtual_tests = QtWidgets.QPushButton("Simulation tests…")
        virtual_tests.clicked.connect(self.open_virtual_tests)
        toolbar.addWidget(virtual_tests)
        online = QtWidgets.QPushButton("Connect / Demo…")
        online.clicked.connect(self.open_online)
        toolbar.addWidget(online)
        layout.addLayout(toolbar)
        self.path_label = QtWidgets.QLabel("Create a new IOC project or open an existing startup file to begin.")
        layout.addWidget(self.path_label)
        selection_row = QtWidgets.QHBoxLayout()
        self.selection_label = QtWidgets.QLabel("Select a project object")
        self.selection_label.setTextFormat(QtCore.Qt.PlainText)
        selection_row.addWidget(self.selection_label, 1)
        self.selection_actions = {}
        for key, label, callback in (
                ("edit", "Edit", self.edit_object),
                ("file", "Open file", self.open_selected_linked_file),
                ("axis", "Axis Config", lambda: self.open_object_online("axis")),
                ("motion", "Motion", lambda: self.open_object_online("motion")),
                ("controller", "Tuning", lambda: self.open_object_online("controller")),
                ("compare", "Compare YAML", self.compare_axis_online),
                ("commission", "Commission…", self.commission_axis),
                ("entries", "Entries", self.browse_slave_entries),
                ("sdo", "SDO", lambda: self.open_object_online("sdo"))):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda checked=False, callback=callback: callback())
            button.hide()
            self.selection_actions[key] = button
            selection_row.addWidget(button)
        layout.addLayout(selection_row)
        vertical = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        layout.addWidget(vertical, 1)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        vertical.addWidget(split)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Project objects"])
        self.tree.currentItemChanged.connect(lambda item, previous: self.select_item(item, 0) if item is not None else None)
        self.tree.itemDoubleClicked.connect(lambda item, column: self.edit_object() if self.row_type(item) == "object" else None)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.context_menu)
        navigation = QtWidgets.QWidget()
        nav_layout = QtWidgets.QVBoxLayout(navigation)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("Filter objects…")
        self.filter.textChanged.connect(self.filter_objects)
        nav_layout.addWidget(self.filter)
        nav_layout.addWidget(self.tree)
        split.addWidget(navigation)
        self.editor = QtWidgets.QPlainTextEdit()
        self.project_highlighter = ProjectSyntaxHighlighter(self.editor.document(), self.editor.palette())
        self.editor.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.editor.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.editor_completion = QtWidgets.QCompleter([], self.editor)
        self.editor_completion.setWidget(self.editor)
        self.editor_completion.setCaseSensitivity(QtCore.Qt.CaseInsensitive)
        self.editor_completion.activated[str].connect(self.insert_entry_completion)
        self.completion_action = QtWidgets.QAction("Complete EtherCAT entry", self.editor) if hasattr(QtWidgets, "QAction") else QtGui.QAction("Complete EtherCAT entry", self.editor)
        self.completion_action.setShortcut("Ctrl+Space")
        self.completion_action.setShortcutContext(QtCore.Qt.WidgetShortcut)
        self.completion_action.triggered.connect(self.complete_entry)
        self.editor.addAction(self.completion_action)
        self.editor.setPlaceholderText("New IOC Project → enter IOC name → choose parent directory → Add Require → Add Slave")
        self.editor.setEnabled(False)
        self.editor.viewport().installEventFilter(self)
        self.editor.textChanged.connect(self.edit_changed)
        self.source_tabs = QtWidgets.QTabWidget()
        self.source_tabs.addTab(self.editor, "Raw source")
        self.parameter_tree = QtWidgets.QTreeWidget()
        self.parameter_tree.setHeaderLabels(["Parameter", "YAML value", "Type / help"])
        self.parameter_tree.setColumnWidth(0, 230)
        self.parameter_tree.itemChanged.connect(self.edit_yaml_parameter)
        self.source_tabs.addTab(self.parameter_tree, "Parameters")
        self.source_tabs.setTabEnabled(1, False)
        self.plant_parameters = QtWidgets.QTreeWidget()
        self.plant_parameters.setHeaderLabels(["Plant parameter", "JSON value"])
        self.plant_parameters.setColumnWidth(0, 260)
        self.plant_parameters.itemChanged.connect(self.edit_plant_parameter)
        self.source_tabs.addTab(self.plant_parameters, "Plant parameters")
        self.source_tabs.setTabEnabled(2, False)
        self.source_tabs.currentChanged.connect(self.refresh_plant_parameters)
        self.source_tabs.currentChanged.connect(self.refresh_yaml_parameters)
        split.addWidget(self.source_tabs)
        self.properties = QtWidgets.QTabWidget()
        self.details = QtWidgets.QTreeWidget()
        self.details.setHeaderLabels(["Field", "Configured / resolved value"])
        self.details.setAlternatingRowColors(True)
        self.details.setUniformRowHeights(True)
        self.details.setColumnWidth(0, 140)
        self.details.itemDoubleClicked.connect(lambda *_: self.edit_object())
        self.properties.addTab(self.details, "Values")
        self.context = QtWidgets.QPlainTextEdit()
        self.context.setReadOnly(True)
        self.properties.addTab(self.context, "Context / Help")
        split.addWidget(self.properties)
        split.setSizes([280, 630, 320])
        self.problems = QtWidgets.QTreeWidget()
        self.problems.setHeaderLabels(["Severity", "Location", "Message"])
        self.problems.itemClicked.connect(self.select_item)
        self.problems.setColumnWidth(0, 85)
        self.problems.setColumnWidth(1, 240)
        problem_panel = QtWidgets.QWidget()
        problem_layout = QtWidgets.QVBoxLayout(problem_panel)
        problem_layout.setContentsMargins(0, 0, 0, 0)
        self.problems_toggle = QtWidgets.QToolButton()
        self.problems_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.problems_toggle.setCheckable(True)
        self.problems_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.problems_toggle.setText("Problems — not validated")
        problem_layout.addWidget(self.problems_toggle)
        problem_layout.addWidget(self.problems)
        self.problems.hide()
        self.problems_toggle.toggled.connect(self.toggle_problems)
        vertical.addWidget(problem_panel)
        self.project_splitter = vertical
        vertical.setCollapsible(1, False)
        vertical.setStretchFactor(0, 1)
        vertical.setStretchFactor(1, 0)
        vertical.setSizes([750, 30])
        self.rebuild_timer = QtCore.QTimer(self)
        self.rebuild_timer.setSingleShot(True)
        self.rebuild_timer.setInterval(400)
        self.rebuild_timer.timeout.connect(self.rebuild)
        self.statusBar().showMessage("Ready — new projects start with Add → Require")
        # Tree shortcuts only: typing in the editor retains normal text shortcuts.
        action_class = getattr(QtGui, "QAction", None) or QtWidgets.QAction
        for title, shortcut, callback in [("Edit Object", "Return", self.edit_object),
                                           ("Copy Objects", QtGui.QKeySequence.Copy, self.copy_objects),
                                           ("Paste Objects", QtGui.QKeySequence.Paste, lambda: self.insert_command(self.copied_objects) if self.copied_objects else None),
                                           ("Remove Objects", "Delete", self.delete_objects),
                                           ("Move Up", "Alt+Up", lambda: self.move_object(-1)),
                                           ("Move Down", "Alt+Down", lambda: self.move_object(1))]:
            action = action_class(title, self.tree)
            action.setShortcut(shortcut)
            action.setShortcutContext(QtCore.Qt.WidgetShortcut)
            action.triggered.connect(lambda checked=False, callback=callback: callback())
            self.tree.addAction(action)

    def editor_macro_scopes(self):
        """Use each linked-file instance independently; never flatten overrides."""
        if not self.model:
            return [{}]
        global_macros = core._project_macro_map_from_tree(self.model)
        scopes = []
        for obj in self.all_objects():
            if obj.linked_file and obj.linked_file.resolve() == self.current:
                scope = dict(global_macros)
                scope.update(dict(obj.command_details))
                scope.update({k: v for k, v in obj.linked_file_details
                              if v not in ("<unresolved>", "<file default>")})
                scopes.append(scope)
        return scopes or [global_macros]

    def macro_hover_text(self, line, column):
        for match in core.MACRO_REF_RE.finditer(line):
            if not match.start() <= column < match.end():
                continue
            expression = match.group(0)
            values = sorted({core._expand_text_macros(expression, scope)
                             for scope in self.editor_macro_scopes()})
            if values == [expression]:
                return expression + "\nUnresolved in project inventory"
            label = "Project estimate (not IOC runtime)"
            if len(values) > 1:
                label = "Different linked-file configurations"
            return expression + "\n" + label + ":\n" + "\n".join(values[:12]) + ("\n…" if len(values) > 12 else "")
        return ""

    def eventFilter(self, watched, event):
        if hasattr(self, "editor") and watched is self.editor.viewport() and event.type() == QtCore.QEvent.ToolTip:
            if self.current and not self.rebuild_timer.isActive():
                cursor = self.editor.cursorForPosition(event.pos())
                line = cursor.block().text()
                column = len(line.encode("utf-16-le")[:cursor.positionInBlock()*2].decode("utf-16-le", errors="ignore"))
                hint = self.macro_hover_text(line, column)
                if hint:
                    import html
                    QtWidgets.QToolTip.showText(event.globalPos(), "<pre>" + html.escape(hint) + "</pre>", self.editor)
                    return True
            QtWidgets.QToolTip.hideText()
            return True
        return super().eventFilter(watched, event)

    def entry_completion_candidates(self, prefix):
        import re
        token = r"(?:[0-9]+|\$\{[A-Za-z0-9_]+(?:=[^}]*)?\}|\$\([A-Za-z0-9_]+(?:=[^)]*)?\))"
        match = re.search(r"(?<![\w.])ec(" + token + r")\.s(" + token + r")\.([A-Za-z_][A-Za-z0-9_]*)?$", prefix)
        if not match:
            return "", []
        partial = match.group(3) or ""
        addresses = set()
        for scope in self.editor_macro_scopes():
            master = core._expand_text_macros(match.group(1), scope)
            slave = core._expand_text_macros(match.group(2), scope)
            if not master.isdecimal() or not slave.isdecimal():
                return partial, []
            addresses.add((int(master), int(slave)))
        if len(addresses) != 1:
            return partial, []
        master, slave = next(iter(addresses))
        # The existing inventory is indexed by slave, not master. Only offer
        # entries for the single known active master.
        masters = set()
        for scope in self.editor_macro_scopes():
            active = scope.get("ECMC_EC_MASTER_ID", scope.get("MASTER_ID", "0"))
            active = core._expand_text_macros(str(active), scope)
            if not active.isdecimal():
                return partial, []
            masters.add(int(active))
        if masters != {master}:
            return partial, []
        entries = [entry for entry in self.slave_entry_choices(str(slave))
                   if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry)
                   and entry.lower().startswith(partial.lower())]
        return partial, entries

    def complete_entry(self):
        if not self.current or self.current.suffix.lower() not in {".yaml", ".yml", ".plc"}:
            return
        self.ensure_fresh_objects()
        cursor = self.editor.textCursor()
        prefix = cursor.block().text().encode("utf-16-le")[:cursor.positionInBlock()*2].decode("utf-16-le", errors="ignore")
        partial, entries = self.entry_completion_candidates(prefix)
        if not entries:
            self.statusBar().showMessage("No unambiguous matching entries. Check the EtherCAT link and macro values.", 4000)
            return
        self._completion_context = (self.current, cursor.position(), partial, self.editor.document().revision())
        self.editor_completion.setModel(QtCore.QStringListModel(entries, self.editor_completion))
        self.editor_completion.setCompletionPrefix(partial)
        rect = self.editor.cursorRect()
        rect.setWidth(max(240, self.editor_completion.popup().sizeHintForColumn(0) + 24))
        self.editor_completion.complete(rect)

    def insert_entry_completion(self, entry):
        context = getattr(self, "_completion_context", None)
        if not context:
            return
        path, position, partial, revision = context
        self._completion_context = None
        cursor = self.editor.textCursor()
        if self.current != path or cursor.position() != position or self.editor.document().revision() != revision:
            return
        cursor.movePosition(QtGui.QTextCursor.Left, QtGui.QTextCursor.KeepAnchor, len(partial))
        cursor.insertText(entry)
        self.editor.setTextCursor(cursor)

    def error(self, text):
        QtWidgets.QMessageBox.critical(self, "Engineering Studio", str(text))

    def edit_changed(self):
        if self.current:
            self.buffers[self.current] = self.editor.toPlainText()
            dirty = self.buffers[self.current] != self.saved[self.current]
            self.path_label.setText(str(self.current) + (" • unsaved" if dirty else ""))
            self.problems.clear()
            self.problems_toggle.setText("Problems — validation outdated")
            self.problems_toggle.setChecked(False)
            self.rebuild_timer.start()
            if self.source_tabs.currentIndex() == 1:
                self.refresh_yaml_parameters()
            elif self.source_tabs.currentIndex() == 2:
                QtCore.QTimer.singleShot(0, self.refresh_plant_parameters)

    def refresh_plant_parameters(self, *_):
        from .ecmc_plant_parameters import scalar_parameters
        enabled = bool(self.current and self.startup and
                       self.current.parent == self.startup.parent / "simulation" and
                       self.current.suffix.lower() == ".json")
        self.plant_parameters.blockSignals(True)
        try:
            self.source_tabs.setTabEnabled(2, enabled)
            self.plant_parameters.clear()
            if not enabled or self.source_tabs.currentIndex() != 2:
                return
            try:
                rows = scalar_parameters(self.editor.toPlainText())
            except ValueError as exc:
                QtWidgets.QTreeWidgetItem(self.plant_parameters, ["Invalid JSON — edit raw source", str(exc)])
                return
            import json
            for path, value in rows:
                item = QtWidgets.QTreeWidgetItem(self.plant_parameters, [
                    " / ".join(map(str, path)), json.dumps(value, ensure_ascii=False)])
                item.setData(0, QtCore.Qt.UserRole, list(path))
                item.setFlags(item.flags() | QtCore.Qt.ItemIsEditable)
        finally:
            self.plant_parameters.blockSignals(False)

    def edit_plant_parameter(self, item, column):
        from .ecmc_plant_parameters import replace_parameter
        path = item.data(0, QtCore.Qt.UserRole)
        if path is None:
            return
        if column != 1:
            QtCore.QTimer.singleShot(0, self.refresh_plant_parameters)
            return
        try:
            updated = replace_parameter(self.editor.toPlainText(), tuple(path), item.text(1),
                                        metadata=self.current.name == "config.json")
        except ValueError as exc:
            self.error(exc)
            QtCore.QTimer.singleShot(0, self.refresh_plant_parameters)
            return
        cursor = QtGui.QTextCursor(self.editor.document())
        cursor.select(QtGui.QTextCursor.Document)
        cursor.insertText(updated)

    def refresh_yaml_parameters(self, *_):
        from .ecmc_structured_yaml import scalar_rows
        self.parameter_tree.blockSignals(True)
        try:
            self.parameter_tree.clear()
            enabled = bool(self.current and self.current.suffix.lower() in (".yaml", ".yml"))
            self.source_tabs.setTabEnabled(1, enabled)
            if not enabled or self.source_tabs.currentIndex() != 1:
                return
            groups = {}
            metadata = self.yaml_parameter_metadata()
            for row in scalar_rows(self.editor.toPlainText()):
                parts = row.path.split(".")
                parent = self.parameter_tree
                for i, part in enumerate(parts[:-1]):
                    key = tuple(parts[:i+1])
                    if key not in groups:
                        groups[key] = QtWidgets.QTreeWidgetItem(parent, [part])
                        groups[key].setFirstColumnSpanned(True)
                    parent = groups[key]
                info = metadata.get(row.path, {})
                declared = str(info.get("type", info.get("types", "")))
                description = str(info.get("description", info.get("doc", "")))
                unit = str(info.get("unit", info.get("units", "")))
                hint = " · ".join(v for v in (declared, unit, description) if v)
                item = QtWidgets.QTreeWidgetItem(parent, [parts[-1], row.value, hint])
                item.setToolTip(2, hint)
                if declared and not core._schema_key_type_matches(row.value, declared):
                    item.setForeground(1, QtGui.QBrush(QtGui.QColor("#c43c3c")))
                    item.setToolTip(2, "Check YAML value type: " + hint)
                item.setData(0, QtCore.Qt.UserRole, row.line)
                item.setToolTip(0, row.path + " — line " + str(row.line))
                item.setToolTip(1, row.value)
                item.setFlags(item.flags() | QtCore.Qt.ItemIsEditable)
            self.parameter_tree.expandToDepth(0)
        finally:
            self.parameter_tree.blockSignals(False)

    def yaml_parameter_metadata(self):
        schema = self.inventory.ecb_schema
        if not schema or not self.current or not self.model:
            return {}
        kinds = {obj.kind for obj in self.all_objects() if obj.linked_file
                 and obj.linked_file.resolve() == self.current}
        kinds &= {"axis", "encoder", "plc"}
        if len(kinds) != 1:
            return {}
        active = core._select_grand_schema_variant(
            next(iter(kinds)), core._parse_simple_yaml_paths(self.editor.toPlainText()), schema)
        definitions = {}
        for name in active["required"] + active["optional"]:
            info = schema.get(name, {})
            if isinstance(info, dict) and isinstance(info.get("schema"), dict):
                definitions.update({key: value for key, value in info["schema"].items()
                                    if isinstance(value, dict)})
        return definitions

    def edit_yaml_parameter(self, item, column):
        from .ecmc_structured_yaml import scalar_rows, replace_scalar
        line = item.data(0, QtCore.Qt.UserRole)
        if line is None or not self.current:
            return
        if column != 1:
            self.refresh_yaml_parameters()
            return
        text = self.editor.toPlainText()
        row = next((r for r in scalar_rows(text) if r.line == line), None)
        if row is None:
            self.refresh_yaml_parameters()
            return
        try:
            updated = replace_scalar(text, row, item.text(1))
        except ValueError as exc:
            self.error(exc)
            self.refresh_yaml_parameters()
            return
        if updated == text:
            return
        # Use the raw document's undo stack, changing only the scalar span.
        block = self.editor.document().findBlockByNumber(line - 1)
        cursor = QtGui.QTextCursor(block)
        original = block.text()
        start = len(original[:row.start].encode("utf-16-le")) // 2
        end = len(original[:row.end].encode("utf-16-le")) // 2
        cursor.setPosition(block.position() + start)
        cursor.setPosition(block.position() + end, QtGui.QTextCursor.KeepAnchor)
        cursor.insertText(item.text(1).strip())

    def show_file(self, path, line=1):
        path = Path(path).resolve()
        if path not in self.buffers:
            try:
                self.buffers[path] = self.saved[path] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                self.error(exc)
                return
        if self.current != path or self.editor.toPlainText() != self.buffers[path]:
            self.editor.blockSignals(True)
            self.editor.setPlainText(self.buffers[path])
            self.editor.blockSignals(False)
        self.current = path
        self.editor.setEnabled(True)
        self.refresh_yaml_parameters()
        self.refresh_plant_parameters()
        self.path_label.setText(str(path) + (" • unsaved" if self.buffers[path] != self.saved[path] else ""))
        block = self.editor.document().findBlockByNumber(max(0, line - 1))
        if block.isValid():
            self.editor.setTextCursor(QtGui.QTextCursor(block))
            self.editor.centerCursor()

    def select_item(self, item, column):
        location = item.data(0, QtCore.Qt.UserRole)
        if location:
            self.show_file(*location)
        self.show_properties(self.object_for_item(item))

    def open_selected_linked_file(self):
        obj = self.object_for_item()
        if obj and obj.linked_file:
            self.show_file(obj.linked_file)

    def update_selection_actions(self, obj):
        from .ecmc_project_commands import OBJECT_TYPES
        keys = set()
        if obj:
            if obj.kind in OBJECT_TYPES:
                keys.add("edit")
            if obj.linked_file:
                keys.add("file")
            if obj.kind in ("axis", "configured_axis"):
                keys.update(("axis", "motion", "controller", "commission"))
                if obj.linked_file and obj.linked_file.suffix.lower() in (".yaml", ".yml"):
                    keys.add("compare")
            elif obj.kind == "slave":
                keys.update(("entries", "sdo"))
        self.selection_label.setText(obj.title if obj else "Select a project object")
        for key, button in self.selection_actions.items():
            button.setVisible(key in keys)

    def commission_axis(self):
        """Non-modal checklist; existing tools retain their normal write controls."""
        self.ensure_fresh_objects()
        obj = self.object_for_item()
        if not obj or obj.kind not in ("axis", "configured_axis"):
            return
        axis_id = str(dict(obj.details).get("AXIS_ID", ""))
        values = self.form("Commission axis — confirm target", [
            ("IOC prefix", QtWidgets.QLineEdit(self.project_online_prefix())),
            ("Axis ID", QtWidgets.QLineEdit(axis_id))])
        if values is None:
            return
        prefix, axis_id = values[0].strip().rstrip(":"), values[1].strip()
        if not prefix or not axis_id.isascii() or not axis_id.isdecimal():
            self.error("Enter an IOC prefix and numeric axis ID.")
            return
        axis_id = str(int(axis_id))
        host = self.project_online_host()
        from .ecmc_commissioning_qt import CommissioningPanel
        def launch(tool):
            if tool == "validate":
                self.tabs.setCurrentIndex(0)
                self.validate()
                return
            try:
                nav = self.open_ioc_workspace(prefix, host)
                if tool != "hardware":
                    action = {"config": "_open_axis_config", "motion": "_open_motion",
                              "tune": "_open_controller", "measure": "_open_iso230"}[tool]
                    getattr(nav, action)({"id": axis_id}, prefix=prefix)
            except Exception as exc:
                self.error(exc)
        def diagnostics():
            from .ecmc_commissioning_diagnostics import suggest
            matches = []
            for index in range(1, self.tabs.count()):
                nav = self.tabs.widget(index)
                key = getattr(nav, "_engineering_connection_key", None)
                if (key and key[:2] == (prefix, host) and key[2] != "DEMO"
                        and not getattr(nav, "_closing", False)
                        and nav._snapshot.get("prefix") == prefix
                        and nav._prefix() == prefix and nav.refresh_btn.isEnabled()):
                    matches.append(nav)
            if len(matches) != 1:
                return ["No unambiguous matching IOC discovery. Open IOC Navigator first."]
            nav = matches[0]
            axes, hardware = [], []
            for item, kind, names in nav._health_items():
                data = item.data(0, nav.DATA_ROLE) or {}
                status = item.text(4)
                if kind == "axis" and str(data.get("id")) == axis_id:
                    axes.append(status)
                elif kind == "hardware":
                    hardware.append((str(data.get("id", "?")), status))
            return suggest(axes, hardware)
        panel = CommissioningPanel(prefix, axis_id, obj.title, launch, diagnostics=diagnostics)
        self.tabs.setCurrentIndex(self.tabs.addTab(panel, "Commission: " + prefix + ":" + axis_id))

    def toggle_problems(self, expanded):
        self.problems.setVisible(expanded)
        self.problems_toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        total = max(100, self.project_splitter.height())
        self.project_splitter.setSizes([max(0, total - 180), 180] if expanded else [total, 0])

    def show_properties(self, obj):
        self.update_selection_actions(obj)
        self.details.clear()
        self.context.clear()
        if not obj:
            return
        try:
            values = self.object_values(obj)
        except (ValueError, OSError):
            values = {}
        resolved = dict(obj.details)
        primary = [(key, str(value)) for key, value in values.items()]
        changed = [(key, value) for key, value in resolved.items()
                   if key not in values or str(values[key]) != str(value)]
        location = [("Source", "{}:{}".format(obj.source.name, obj.line))]
        if obj.linked_file:
            location.append(("Linked file", str(obj.linked_file)))
        for label, pairs in [("Configuration", primary), ("Resolved / derived", changed),
                             ("Linked file macros", list(obj.linked_file_details)), ("Location", location)]:
            if not pairs:
                continue
            group = QtWidgets.QTreeWidgetItem(self.details, [label])
            group.setFirstColumnSpanned(True)
            for key, value in pairs:
                row = QtWidgets.QTreeWidgetItem(group, [str(key), str(value)])
                row.setToolTip(1, str(value))
            group.setExpanded(label in ("Configuration", "Resolved / derived"))
        from .ecmc_project_commands import OBJECT_TYPES
        script = OBJECT_TYPES.get(obj.kind, ("", "", ""))[1]
        if obj.kind == "require" and values.get("MODULE") == "ecmccfg":
            script = "startup.cmd"
        paths = self.inventory.module_scripts.get(script, [])
        help_text = "{}\n{}:{}\n\n{}".format(obj.title, obj.source, obj.line, obj.summary)
        if paths:
            try:
                docs = []
                for line in paths[0].read_text(encoding="utf-8").splitlines():
                    if line.strip() and not line.lstrip().startswith("#"):
                        break
                    docs.append(line)
                help_text += "\n\n" + str(paths[0]) + "\n" + "\n".join(docs)
            except OSError:
                pass
        self.context.setPlainText(help_text)

    def select_location(self, path, line):
        for (source, number, _kind), item in self.object_items.items():
            if source == Path(path).resolve() and number == line:
                self.tree.setCurrentItem(item)
                self.tree.scrollToItem(item)
                self.show_properties(self.object_for_item(item))
                return

    def filter_objects(self, *_):
        text = self.filter.text().strip().lower()
        def visit(item, ancestor_matches=False):
            matches = not text or text in (item.text(0) + " " + item.toolTip(0)).lower()
            child_matches = [visit(item.child(i), ancestor_matches or matches) for i in range(item.childCount())]
            visible = ancestor_matches or matches or any(child_matches)
            item.setHidden(not visible)
            if text and any(child_matches):
                item.setExpanded(True)
            return visible
        for index in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(index))

    def confirm_switch(self):
        if not any(text != self.saved[path] for path, text in self.buffers.items()):
            return True
        choice = QtWidgets.QMessageBox.question(
            self, "Unsaved project", "Save changes before leaving this project?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        return self.save_all() if choice == QtWidgets.QMessageBox.Save else choice == QtWidgets.QMessageBox.Discard

    def load_project(self, path, confirm=True):
        path = Path(path).resolve()
        if confirm and not self.confirm_switch():
            return
        try:
            text = path.read_text(encoding="utf-8")
            parameters = parameters_path(path)
            parameter_text = parameters.read_text(encoding="utf-8") if parameters and parameters.exists() else None
        except (OSError, UnicodeError) as exc:
            self.error(exc)
            return
        self.rebuild_timer.stop()
        self.startup = path
        self.undo_objects.clear()
        self.redo_objects.clear()
        self.buffers = {path: text}
        if parameter_text is not None:
            self.buffers[parameters] = parameter_text
        self.saved = dict(self.buffers)
        self.online_prefix = "IOC:ECMC"
        self.online_host = ""
        self.problems.clear()
        self.details.clear()
        self.context.clear()
        self.show_file(path)
        self.rebuild()

    def open_project_dialog(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Open IOC project directory", str(self.startup.parent) if self.startup else str(Path.cwd()),
        )
        if directory:
            self.load_project_directory(directory)

    def load_project_directory(self, directory):
        directory = Path(directory).expanduser().resolve()
        for extension in ("cmd", "script"):
            preferred = directory / (directory.name + "_startup." + extension)
            if preferred.is_file():
                self.load_project(preferred)
                return
        candidates = sorted(
            path for extension in ("cmd", "script")
            for path in directory.glob("*_startup." + extension) if path.is_file()
        )
        for extension in ("cmd", "script"):
            conventional = directory / ("startup." + extension)
            if conventional.is_file():
                candidates.append(conventional)
        if not candidates:
            self.error("No startup file found in {}.\nExpected *_startup.cmd, *_startup.script, startup.cmd or startup.script. Use Open Startup File for another filename.".format(directory))
            return
        if len(candidates) == 1:
            self.load_project(candidates[0])
            return
        filename, accepted = QtWidgets.QInputDialog.getItem(
            self, "Choose startup file", "This directory contains multiple startup files:",
            [path.name for path in candidates], 0, False,
        )
        if accepted:
            self.load_project(directory / filename)

    def open_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open startup", "", "Startup (*.cmd *.iocsh *.script);;All files (*)")
        if path:
            self.load_project(path)

    def new_project(self):
        name_field = QtWidgets.QLineEdit()
        name_field.setPlaceholderText("MTEST04-MTN-CPP-LOGIC")
        values = self.form("New IOC Project", [("IOC name", name_field)])
        if values is None:
            return
        name = values[0].strip()
        # Validate before asking for the destination directory.
        import re
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", name):
            self.error("Use an IOC name containing letters, digits, underscores or hyphens.")
            return
        parent = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose parent directory for " + name,
            str(self.startup.parent.parent) if self.startup else str(Path.cwd()),
        )
        if not parent or not self.confirm_switch():
            return
        try:
            path = create_ioc_project(parent, name)
        except (OSError, ValueError) as exc:
            self.error("Cannot create IOC project: " + str(exc))
            return
        self.load_project(path, confirm=False)
        self.online_prefix = name
        self.online_host = ""
        self.statusBar().showMessage("Created {}. Edit its parameters file or use Add to build the startup.".format(name))

    def new_startup_file(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "New startup", "startup.cmd", "Startup (*.cmd)")
        if not path:
            return
        if not self.confirm_switch():
            return
        try:
            with Path(path).open("x", encoding="utf-8") as stream:
                stream.write("# ecmc startup configuration\n")
        except OSError as exc:
            self.error(exc)
            return
        self.load_project(path, confirm=False)

    def save_all(self):
        try:
            # Check every destination before writing any of this save operation.
            for path, text in self.buffers.items():
                if text != self.saved[path]:
                    if (self.saved[path] is None and path.exists()) or (self.saved[path] is not None and path.read_text(encoding="utf-8") != self.saved[path]):
                        self.error("File changed outside Studio; resolve before saving:\n" + str(path))
                        return False
            for path, text in self.buffers.items():
                if text != self.saved[path]:
                    if self.saved[path] is None:
                        path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text, encoding="utf-8")
                    self.saved[path] = text
        except (OSError, UnicodeError) as exc:
            self.error(exc)
            return False
        if self.current:
            self.path_label.setText(str(self.current))
        self.rebuild()
        self.statusBar().showMessage("Project saved", 4000)
        return True

    def rebuild(self):
        if not self.startup:
            return
        try:
            model = core.build_startup_tree(self.startup, self.buffers[self.startup], self.inventory, self.buffers)
        except Exception as exc:
            self.statusBar().showMessage("Cannot parse project: " + str(exc))
            return
        selected = self.object_for_item()
        file_selection = (self.tree.currentItem().data(0, QtCore.Qt.UserRole)[0]
                          if self.row_type() in {"file", "parameters", "project_file"} else None)
        selected_key = (selected.source.resolve(), selected.line, selected.kind) if selected else None
        expanded = {key for key, item in self.object_items.items() if item.isExpanded()}
        self.model = model
        self.object_items = {}
        self.tree.blockSignals(True)
        self.tree.clear()
        for node in model.files:
            parent = QtWidgets.QTreeWidgetItem(self.tree, [node.path.name])
            parent.setToolTip(0, str(node.path))
            parent.setData(0, QtCore.Qt.UserRole, (node.path, 1))
            parent.setData(0, ROW_ROLE, "file")
            if node.path == file_selection:
                self.tree.setCurrentItem(parent)
            if node.path in self.buffers and self.buffers[node.path] != self.saved[node.path]:
                parent.setText(0, node.path.name + " *")
            slaves, axes, plcs = {}, {}, {}
            for obj in node.objects:
                owner = parent
                if obj.kind in {"component", "ecsdo", "ecdataitem", "slave_config"}:
                    owner = slaves.get(obj.parent_slave_id, parent)
                elif obj.kind == "encoder":
                    owner = axes.get(obj.parent_axis_line, parent)
                elif obj.kind in {"plcvar_analog", "plcvar_binary"}:
                    owner = plcs.get(obj.parent_plc_id, parent)
                item = QtWidgets.QTreeWidgetItem(owner, [obj.title])
                item.setToolTip(0, obj.summary)
                item.setData(0, QtCore.Qt.UserRole, (obj.source, obj.line))
                item.setData(0, OBJECT_ROLE, obj)
                item.setData(0, ROW_ROLE, "object")
                key = (obj.source.resolve(), obj.line, obj.kind)
                self.object_items[key] = item
                item.setExpanded(key in expanded)
                if obj.kind == "slave":
                    slaves[obj.slave_id] = item
                elif obj.kind == "axis":
                    axes[obj.line] = item
                elif obj.kind == "plc":
                    plcs[core._parse_int_value(dict(obj.details).get("PLC_ID", ""))] = item
                if obj.linked_file:
                    linked = QtWidgets.QTreeWidgetItem(item, [obj.linked_file.name])
                    linked.setData(0, QtCore.Qt.UserRole, (obj.linked_file, 1))
                    linked.setData(0, OBJECT_ROLE, obj)
                    linked.setData(0, ROW_ROLE, "linked")
                    if obj.linked_file.resolve() in self.buffers and self.buffers[obj.linked_file.resolve()] != self.saved[obj.linked_file.resolve()]:
                        linked.setText(0, obj.linked_file.name + " *")
                    elif not obj.linked_file.exists():
                        linked.setText(0, obj.linked_file.name + " (missing)")
            parent.setExpanded(True)
        parameters = parameters_path(self.startup)
        if parameters in self.buffers:
            dirty = self.buffers[parameters] != self.saved[parameters]
            item = QtWidgets.QTreeWidgetItem(self.tree, [parameters.name + (" *" if dirty else "")])
            item.setToolTip(0, str(parameters))
            item.setData(0, QtCore.Qt.UserRole, (parameters, 1))
            item.setData(0, ROW_ROLE, "parameters")
            if file_selection == parameters:
                self.tree.setCurrentItem(item)
        simulation = self.startup.parent / "simulation"
        if simulation.is_dir():
            simulation_item = QtWidgets.QTreeWidgetItem(self.tree, ["Simulation"])
            simulation_item.setToolTip(0, str(simulation))
            simulation_item.setData(0, ROW_ROLE, "project_directory")

            def add_directory(parent, directory):
                try:
                    entries = sorted(
                        (entry for entry in directory.iterdir()
                         if not entry.name.startswith(".") and entry.name != "__pycache__"),
                        key=lambda entry: (not entry.is_dir(), entry.name.lower()),
                    )
                except OSError:
                    return
                for entry in entries:
                    if entry.is_dir() and not entry.is_symlink():
                        child = QtWidgets.QTreeWidgetItem(parent, [entry.name])
                        child.setToolTip(0, str(entry))
                        child.setData(0, ROW_ROLE, "project_directory")
                        add_directory(child, entry)
                    elif entry.is_file() and entry.suffix != ".pyc":
                        path = entry.resolve()
                        dirty = path in self.buffers and self.buffers[path] != self.saved[path]
                        child = QtWidgets.QTreeWidgetItem(parent, [entry.name + (" *" if dirty else "")])
                        child.setToolTip(0, str(path))
                        child.setData(0, QtCore.Qt.UserRole, (path, 1))
                        child.setData(0, ROW_ROLE, "project_file")
                        if file_selection == path:
                            self.tree.setCurrentItem(child)

            add_directory(simulation_item, simulation)
            simulation_item.setExpanded(True)
        if selected_key in self.object_items:
            self.tree.setCurrentItem(self.object_items[selected_key])
            self.show_properties(self.object_for_item())
        self.tree.blockSignals(False)
        self.show_properties(self.object_for_item())
        self.filter_objects()

    def review_deployment(self):
        """Review current sources and validation; never contact or restart an IOC."""
        import difflib
        if not self.startup:
            self.error("Open an IOC project first.")
            return
        try:
            result = core.validate_project(self.startup, self.buffers[self.startup],
                                           self.inventory, self.buffers)
            prefix = self.project_online_prefix()
            host = self.project_online_host()
        except Exception as exc:
            self.error(exc)
            return
        dirty = [(path, value) for path, value in self.buffers.items()
                 if value != self.saved[path]]
        errors = [issue for issue in result.issues if issue.severity.lower() == "error"]
        warnings = [issue for issue in result.issues if issue.severity.lower() != "error"]
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Deployment review — offline only")
        dialog.resize(850, 620)
        layout = QtWidgets.QVBoxLayout(dialog)
        summary = QtWidgets.QLabel(
            f"Configured target: {prefix} @ {host or '(host unspecified)'}\\n"
            f"Unsaved files: {len(dirty)}   Errors: {len(errors)}   Other issues: {len(warnings)}\\n"
            "This review does not transfer files, restart an IOC or write live PVs.")
        summary.setTextFormat(QtCore.Qt.PlainText)
        summary.setWordWrap(True)
        layout.addWidget(summary)
        views = QtWidgets.QTabWidget()
        issues = QtWidgets.QPlainTextEdit()
        issues.setReadOnly(True)
        issues.setPlainText("\\n".join(
            f"{i.severity}: {i.source}:{i.line}: {i.message}" for i in result.issues)
            or "No issues reported by the offline validator.")
        views.addTab(issues, "Validation")
        changes = QtWidgets.QPlainTextEdit()
        changes.setReadOnly(True)
        changes.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        changes.setPlainText("\\n".join("".join(difflib.unified_diff(
            (self.saved[path] or "").splitlines(keepends=True), value.splitlines(keepends=True),
            fromfile=str(path) + " (saved)", tofile=str(path) + " (edited)"))
            for path, value in dirty) or "No unsaved changes in the current editor buffers.")
        views.addTab(changes, "Unsaved changes")
        layout.addWidget(views)
        acknowledge = QtWidgets.QCheckBox("I have reviewed the validation issues and source changes")
        layout.addWidget(acknowledge)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        save = buttons.addButton("Save reviewed local files", QtWidgets.QDialogButtonBox.AcceptRole)
        save.setEnabled(False)
        acknowledge.toggled.connect(lambda checked: save.setEnabled(
            bool(checked and dirty and not errors)))
        buttons.rejected.connect(dialog.reject)
        save.clicked.connect(dialog.accept)
        layout.addWidget(buttons)
        if dialog.exec() == QtWidgets.QDialog.Accepted and dirty and not errors and acknowledge.isChecked():
            self.save_all()

    def validate(self):
        if not self.startup:
            return
        self.problems.clear()
        self.problems_toggle.setText("Problems — validation not completed")
        try:
            result = core.validate_project(self.startup, self.buffers[self.startup], self.inventory, self.buffers)
        except Exception as exc:
            self.error(exc)
            return
        for issue in result.issues:
            item = QtWidgets.QTreeWidgetItem(self.problems, [issue.severity, "{}:{}".format(issue.source.name, issue.line), issue.message])
            item.setData(0, QtCore.Qt.UserRole, (issue.source, issue.line))
        count = len(result.issues)
        self.problems_toggle.setText("Problems — {} issue(s)".format(count))
        self.problems_toggle.setChecked(bool(count))
        self.statusBar().showMessage("Validation: {} issue(s)".format(count))

    def form(self, title, fields):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(title)
        layout = QtWidgets.QFormLayout(dialog)
        for label, widget in fields:
            layout.addRow(label, widget)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        try:
            if dialog.exec() != QtWidgets.QDialog.Accepted:
                return None
            # Read children while their owning dialog is still alive. Callers
            # receive plain values, never widgets whose parent may be deleted.
            values = []
            for _label, widget in fields:
                if isinstance(widget, QtWidgets.QCheckBox):
                    values.append(widget.isChecked())
                elif isinstance(widget, QtWidgets.QComboBox):
                    values.append(widget.currentText())
                elif isinstance(widget, QtWidgets.QSpinBox):
                    values.append(widget.value())
                else:
                    values.append(widget.text())
            return values
        finally:
            dialog.deleteLater()

    def append_command(self, command):
        self.insert_command(command)

    def add_require(self):
        self.add_object("require")

    def add_slave(self):
        self.add_object("slave")

    def open_virtual_tests(self):
        from .ecmc_virtual_tests_qt import VirtualTestsPanel
        for index in range(1, self.tabs.count()):
            widget = self.tabs.widget(index)
            if isinstance(widget, VirtualTestsPanel):
                self.tabs.setCurrentIndex(index)
                return
        panel = VirtualTestsPanel(Path(__file__).resolve().parents[1],
                                  lambda: self.simulation_console is not None
                                  and self.simulation_console.is_running())
        self.tabs.setCurrentIndex(self.tabs.addTab(panel, "Virtual commissioning tests"))

    def simulate_project(self):
        from .ecmc_virtual_tests_qt import VirtualTestsPanel
        for index in range(1, self.tabs.count()):
            widget = self.tabs.widget(index)
            if isinstance(widget, VirtualTestsPanel) and widget.is_running():
                self.error("Stop the virtual commissioning tests before starting a simulation.")
                return
        if self.simulation_console is not None and self.simulation_console.is_running():
            self.tabs.setCurrentWidget(self.simulation_console)
            self.statusBar().showMessage("A simulation is already running. Stop it before starting another project.")
            return
        if self.startup is None:
            self.error("Open or create an IOC project before starting a simulation.")
            return
        try:
            command = simulation_command(self.startup, Path(__file__).resolve().parents[1])
        except ValueError as exc:
            self.error(exc)
            return
        if any(text != self.saved[path] for path, text in self.buffers.items()):
            choice = QtWidgets.QMessageBox.question(
                self, "Save before simulation", "Save all project changes before running the simulation?",
                QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Save,
            )
            if choice != QtWidgets.QMessageBox.Save or not self.save_all():
                return
        repository = Path(__file__).resolve().parents[1]
        project_launcher = project_simulation_launcher(self.startup)
        try:
            project_config = project_simulation_config(self.startup) if project_launcher else {}
            project_ioc_name = project_config.get("ioc_name")
        except ValueError as exc:
            self.error(exc)
            return
        from .ecmc_sim_preflight import preflight_rows
        try:
            preflight = core.build_startup_tree(self.startup, self.buffers[self.startup],
                                                self.inventory, self.buffers)
            compatibility = preflight_rows(obj for node in preflight.files for obj in node.objects)
        except (ValueError, OSError) as exc:
            self.error("Cannot inspect simulation configuration: " + str(exc))
            return
        options = SimulationOptionsDialog(self, project_launcher, project_ioc_name, compatibility)
        simulation_dir = self.startup.parent / "simulation"
        for filename, field in (("mechanics.json", options.mechanics_config),
                                ("native.json", options.model_settings)):
            candidate = simulation_dir / filename
            if candidate.is_file():
                field.setText(str(candidate))
        if options.mechanics_config.text().strip() and not project_launcher:
            options.plant_source.setCurrentIndex(options.plant_source.findData("mechanical"))
        if options.exec_() != QtWidgets.QDialog.Accepted:
            return
        try:
            command = (project_simulation_command(
                self.startup, repository, options.image.text(), options.local_sources.isChecked())
                       if options.uses_project_plant() else None)
            mechanical = None
            if options.uses_mechanical_plant():
                from .ecmc_simulation_qt import mechanical_command
                mechanical = mechanical_command(repository, options.mechanics_config.text().strip(),
                    options.model_settings.text().strip() or None)
            custom_plant = command is not None
            ioc_name = project_ioc_name if custom_plant else "SIMIOC"
            ioc_shell = project_config.get("ioc_shell", False) if custom_plant else True
            if command is None:
                command = simulation_command(self.startup, repository,
                                             options.image.text(), options.uses_generic_plant(),
                                             options.local_sources.isChecked(),
                                             options.model_settings.text().strip() if options.uses_generic_plant() else None)
        except ValueError as exc:
            self.error(exc)
            return
        # Check before launching Podman, including any requested image build.
        try:
            from .ecmc_simulation_qt import check_simulation_ports
            check_simulation_ports()
        except ValueError as exc:
            self.error(exc)
            return
        console = SimulationConsole(command, self.startup.parent, self,
                                    stop_with_interrupt=custom_plant, ioc_name=ioc_name,
                                    ioc_shell=ioc_shell, mechanical=mechanical)
        if self.simulation_console is not None:
            old = self.simulation_console
            self.tabs.removeTab(self.tabs.indexOf(old))
            old.deleteLater()
        self.simulation_console = console
        tab_title = ("Simulation — Mechanical plant" if mechanical else
                     "Simulation — Project plant" if custom_plant else "Simulation — SIMIOC")
        self.tabs.setCurrentIndex(self.tabs.addTab(console, tab_title))
        close_button = QtWidgets.QToolButton(self.tabs)
        close_button.setText("×")
        close_button.setToolTip("Close simulation tab (stops a running IOC)")
        close_button.setAccessibleName("Close simulation tab")
        close_button.clicked.connect(self.close_simulation_tab)
        self.tabs.tabBar().setTabButton(self.tabs.indexOf(console), QtWidgets.QTabBar.RightSide, close_button)
        console.start()

    def close_simulation_tab(self):
        console = self.simulation_console
        if console is None:
            return
        if console.is_running():
            if not getattr(console, "close_when_stopped", False):
                console.close_when_stopped = True
                console.process.stateChanged.connect(
                    lambda state: QtCore.QTimer.singleShot(0, self.close_simulation_tab)
                    if state == QtCore.QProcess.NotRunning else None)
            console.request_stop()
            return
        self.tabs.removeTab(self.tabs.indexOf(console))
        self.simulation_console = None
        console.deleteLater()

    def _project_parameter(self, key):
        """Read a scalar parameter from the current editor buffer."""
        if self.startup:
            parameters = parameters_path(self.startup)
            if parameters and (parameters in self.buffers or parameters.exists()):
                for entry in core._parse_simple_yaml_paths(self.source_text(parameters)):
                    if entry.path == key:
                        raw = (entry.value or "").strip()
                        if raw.lower() in {"", "null", "~"}:
                            return ""
                        return core._normalize_value(raw).strip()
        return ""

    def project_online_host(self):
        return self._project_parameter("ioc_host") or self.online_host

    def project_online_prefix(self):
        return self._project_parameter("ioc_name") or self.online_prefix

    def open_online(self):
        try:
            default_prefix = self.project_online_prefix()
            default_host = self.project_online_host()
        except (OSError, UnicodeError) as exc:
            self.error(exc)
            return
        prefix = QtWidgets.QLineEdit(default_prefix)
        host = QtWidgets.QLineEdit(default_host)
        demo = QtWidgets.QCheckBox("Use offline sample objects")
        values = self.form("Open IOC workspace", [("IOC prefix", prefix), ("SSH host (optional)", host), ("Demo", demo)])
        if values is None:
            return
        prefix_text, host_text, use_demo = values
        prefix_text, host_text = prefix_text.strip(), host_text.strip()
        if not prefix_text:
            self.error("Enter an IOC prefix.")
            return
        self.online_prefix, self.online_host = prefix_text, host_text
        try:
            self.open_ioc_workspace(prefix_text, host_text, demo=use_demo)
        except Exception as exc:
            self.error(exc)

    def project_overview_data(self):
        """Read existing inventory only; never initiate EPICS discovery here."""
        groups = (("EtherCAT slaves", "slave", "hardware"),
                  ("Motion axes", "axis", "axes"),
                  ("PLCs", "plc", "plcs"),
                  ("State machines", "master_slave_sm", "state_machines"))
        objects = self.all_objects() if self.model else []
        prefix = self.project_online_prefix().strip().rstrip(":")
        host = self.project_online_host().strip()
        workspaces = []
        for index in range(1, self.tabs.count()):
            widget = self.tabs.widget(index)
            key = getattr(widget, "_engineering_connection_key", None)
            if not key or key[:2] != (prefix, host) or getattr(widget, "_closing", False):
                continue
            snapshot = getattr(widget, "_snapshot", {})
            current = (snapshot.get("prefix") == prefix
                       and widget._prefix() == prefix
                       and widget.refresh_btn.isEnabled())
            workspaces.append((widget, key[2], snapshot if current else None))
        counts = [(label, sum(obj.kind == kind for obj in objects), field)
                  for label, kind, field in groups]
        return prefix, host, counts, workspaces

    def open_project_overview(self):
        if not self.startup:
            self.statusBar().showMessage("Open a project first", 5000)
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Project / IOC Overview")
        layout = QtWidgets.QVBoxLayout(dialog)
        target = QtWidgets.QLabel()
        target.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(target)
        connection = QtWidgets.QComboBox()
        layout.addWidget(connection)
        table = QtWidgets.QTreeWidget()
        table.setHeaderLabels(["Object type", "Configured", "Discovered"])
        table.setRootIsDecorated(False)
        table.setMinimumWidth(440)
        layout.addWidget(table)
        note = QtWidgets.QLabel("Runtime inventory is from the last discovery. Counts and IDs are not proof of identical configurations; axis groups are not explicitly represented by the project parser.")
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        compare = QtWidgets.QPushButton("Compare objects…")
        details = QtWidgets.QPushButton("Open IOC Overview")
        refresh = QtWidgets.QPushButton("Refresh view")
        connect = QtWidgets.QPushButton("Connect…")
        close = QtWidgets.QPushButton("Close")
        for button in (compare, details, refresh, connect, close):
            row.addWidget(button)
        layout.addLayout(row)
        state = {"workspaces": [], "counts": []}

        def render():
            index = connection.currentIndex()
            entry = state["workspaces"][index] if 0 <= index < len(state["workspaces"]) else None
            snapshot = entry[2] if entry else None
            table.clear()
            for label, configured, field in state["counts"]:
                discovered = str(len(snapshot.get(field, []))) if snapshot is not None and field in snapshot else "—"
                QtWidgets.QTreeWidgetItem(table, [label, str(configured), discovered])
            details.setEnabled(snapshot is not None)
            compare.setEnabled(snapshot is not None)

        def reload():
            try:
                if self.rebuild_timer.isActive():
                    self.rebuild_timer.stop()
                    self.rebuild()
                prefix, host, counts, workspaces = self.project_overview_data()
            except (OSError, UnicodeError) as exc:
                self.error(exc)
                return
            target.setText("IOC: " + prefix + ("  |  Host: " + host if host else ""))
            state.update(workspaces=workspaces, counts=counts)
            connection.blockSignals(True)
            connection.clear()
            for _, mode, snapshot in workspaces:
                connection.addItem(mode + (" — inventory available" if snapshot is not None else " — refresh required"))
            if not workspaces:
                connection.addItem("No matching IOC workspace")
            connection.blockSignals(False)
            render()

        def open_details():
            index = connection.currentIndex()
            if not 0 <= index < len(state["workspaces"]):
                return
            navigator, _, _ = state["workspaces"][index]
            _, _, _, current = self.project_overview_data()
            if not any(widget is navigator and snapshot is not None for widget, _, snapshot in current):
                reload()
                return
            self.tabs.setCurrentWidget(navigator)
            navigator._open_ioc_dashboard()
            dialog.accept()

        def open_comparison():
            index = connection.currentIndex()
            if not 0 <= index < len(state["workspaces"]):
                return
            navigator, mode, _ = state["workspaces"][index]
            _, _, _, current = self.project_overview_data()
            snapshot = next((data for widget, _, data in current if widget is navigator), None)
            if snapshot is None:
                reload()
                return
            self.show_inventory_comparison(snapshot, mode)

        compare.clicked.connect(open_comparison)
        connection.currentIndexChanged.connect(render)
        refresh.clicked.connect(reload)
        details.clicked.connect(open_details)
        connect.clicked.connect(lambda: (dialog.accept(), self.open_online()))
        close.clicked.connect(dialog.reject)
        reload()
        dialog.exec()
        dialog.deleteLater()

    def show_inventory_comparison(self, snapshot, mode):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Project / IOC object comparison")
        dialog.resize(900, 460)
        layout = QtWidgets.QVBoxLayout(dialog)
        note = QtWidgets.QLabel(
            "{} — {}. Read-only comparison of explicit startup parameters and object IDs. "
            "Not discovered does not prove absence; names/types are indicative only. "
            "Implicit IDs, YAML-only values, axis groups and additional masters require manual verification."
            .format(mode, snapshot.get("prefix", "")))
        note.setTextFormat(QtCore.Qt.PlainText)
        note.setWordWrap(True)
        layout.addWidget(note)
        table = QtWidgets.QTreeWidget()
        table.setRootIsDecorated(False)
        table.setHeaderLabels(["Object", "ID", "Configured", "Discovered", "Result"])
        layout.addWidget(table)
        objects = self.all_objects()
        rows = compare_startup_parameters(objects, snapshot) + compare_inventory(objects, snapshot)
        for result in rows:
            item = QtWidgets.QTreeWidgetItem(table, [result.group, result.identifier,
                result.configured, result.discovered, result.status])
            if result.source is not None:
                item.setData(0, QtCore.Qt.UserRole, (result.source, result.line))
                item.setToolTip(0, "{}:{}".format(result.source, result.line))
        for col in (0, 1, 4):
            table.resizeColumnToContents(col)
        table.setColumnWidth(2, 220)
        table.setColumnWidth(3, 160)
        def open_source(item, column):
            location = item.data(0, QtCore.Qt.UserRole)
            if location:
                dialog.accept()
                self.tabs.setCurrentIndex(0)
                self.select_location(*location)
        table.itemDoubleClicked.connect(open_source)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(dialog.reject)
        layout.addWidget(close)
        dialog.exec()
        dialog.deleteLater()

    def update_session_label(self, *_):
        widget = self.tabs.currentWidget()
        key = getattr(widget, "_engineering_connection_key", None)
        if key:
            prefix, host, mode = key
            label = {"DEMO": "DEMO — synthetic data", "SIMULATION": "SIMULATION — IOC",
                     "EPICS": "LIVE EPICS — target"}.get(mode, mode)
            self.session_label.setText(label + ": " + prefix)
            self.session_label.setToolTip("Configured connection target; not proof of connectivity." +
                                          (" SSH host: " + host if host else ""))
        elif widget is not None and widget is self.simulation_console:
            self.session_label.setText("SIMULATION — console")
            self.session_label.setToolTip("Simulation process; see console for running status.")
        else:
            self.session_label.setText("OFFLINE — project editor")
            self.session_label.setToolTip("Editing project sources; no live parameter writes here.")

    def open_ioc_workspace(self, prefix, host="", demo=False):
        """Reuse an existing live tab only for the exact connection/session."""
        from ecmc_ioc_navigator import IocNavigator
        prefix = prefix.strip().rstrip(":")
        host = host.strip()
        if not prefix:
            raise ValueError("IOC prefix is required")
        mode = "DEMO" if demo else "SIMULATION" if os.environ.get("ECMC_ONLINE_SESSION") == "simulation" else "EPICS"
        key = (prefix, host, mode)
        for index in range(1, self.tabs.count()):
            widget = self.tabs.widget(index)
            if getattr(widget, "_engineering_connection_key", None) == key and not getattr(widget, "_closing", False):
                self.tabs.setCurrentIndex(index)
                return widget
        navigator = IocNavigator(prefix=prefix, ssh_host=host, demo=bool(demo))
        # Bind the preset directory to this workspace, never to a global cwd.
        if self.startup is not None and (prefix == self.project_online_prefix().strip().rstrip(":") or mode == "SIMULATION") and not demo:
            navigator._excitation_cfg_dir = str(Path(self.startup).resolve().parent / "cfg")
        navigator._engineering_connection_key = key
        title = "Demo IOC" if demo else ("Simulation: " + prefix if mode == "SIMULATION" else prefix)
        self.tabs.setCurrentIndex(self.tabs.addTab(navigator, title))
        return navigator

    def closeEvent(self, event):
        if self.confirm_switch():
            # Embedded QMainWindows must receive their own close events (motion
            # and measurement tools perform cleanup in those handlers).
            for index in range(1, self.tabs.count()):
                tab = self.tabs.widget(index)
                for tool in list(getattr(tab, "_embedded_tools", [])):
                    if not tool.close():
                        event.ignore()
                        return
                if not tab.close():
                    self.tabs.setCurrentWidget(tab)
                    event.ignore()
                    return
            event.accept()
        else:
            event.ignore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--startup", type=Path)
    args = parser.parse_args()
    from .ecmc_crash import install
    crash_log = install()
    app = QtWidgets.QApplication(sys.argv[:1])
    window = EngineeringWindow()
    if args.startup:
        window.load_project(args.startup)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

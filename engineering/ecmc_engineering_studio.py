"""Legacy Tk workspace; shared parsing and validation live in ecmc_project_backend."""
from . import ecmc_project_backend as _backend
# Preserve legacy imports, including private helpers used by external scripts.
globals().update({name: value for name, value in vars(_backend).items()
                  if not name.startswith("__")})

class ValidatorApp:
    def __init__(self, root, initial_startup: Optional[Path] = None) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.root.title("ecmc Engineering Studio")
        self.root.geometry("1480x900")

        self.ecmccfg_root = _find_ecmccfg_root(initial_startup)
        self.inventory = _build_repository_inventory(self.ecmccfg_root)

        self.startup_var = tk.StringVar(value=str(initial_startup) if initial_startup else "")
        self.editor_file_var = tk.StringVar(value="(no file selected)")
        self.editor_search_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready")
        self.online_ioc_prefix_var = tk.StringVar(value="")
        self.online_ssh_host_var = tk.StringVar(value="")
        self.editor_auto_complete_var = tk.BooleanVar(value=True)
        self.editor_macro_hover_var = tk.BooleanVar(value=True)
        self.tree_view_mode_var = tk.StringVar(value="Flow")
        self.tree_filter_var = tk.StringVar(value="All")
        self.tree_sort_var = tk.StringVar(value="Flow")
        self.tree_search_var = tk.StringVar(value="")
        self.tree_compact_var = tk.BooleanVar(value=False)
        self.tree_overview_var = tk.StringVar(value="No objects loaded")
        self.tree_view_toggle_var = tk.StringVar(value="Show Objects")
        self.tree_error_var = tk.StringVar(value="0 errors")
        self.tree_warning_var = tk.StringVar(value="0 warnings")
        self.tree_unsaved_var = tk.StringVar(value="0 unsaved")
        self.tree_missing_var = tk.StringVar(value="0 missing")
        self.inventory_var = tk.StringVar(
            value=(
                f"{len(self.inventory.module_scripts)} scripts  •  "
                f"{len(self.inventory.hardware_descs)} HW_DESC"
            )
        )

        self.file_buffers: Dict[Path, str] = {}
        self.current_edit_path: Optional[Path] = None
        self.latest_result: Optional[ValidationResult] = None
        self.latest_startup_tree: Optional[StartupTreeModel] = None
        self.startup_item_map: Dict[str, Tuple[str, object]] = {}
        self.validation_issue_tree = None
        self.validation_summary_var = tk.StringVar(value="No validation results yet.")
        self.issue_item_map: Dict[str, ValidationIssue] = {}
        self.param_notebook = None
        self.selection_header_var = tk.StringVar(value="No object selected")
        self.object_action_hint_var = tk.StringVar(value="Select an object to edit, open a linked file, or add a macro.")
        self.help_summary_var = tk.StringVar(value="Select an object to see targeted problems and suggestions.")
        self.context_tree = None
        self.context_open_button = None
        self.context_edit_button = None
        self.context_macro_button = None
        self.help_issue_tree = None
        self.help_issue_item_map: Dict[str, ValidationIssue] = {}
        self.help_issue_action_map: Dict[str, Tuple[str, object]] = {}
        self.help_suggestion_list = None
        self.help_suggestion_actions: List[Optional[str]] = []
        self.help_open_button = None
        self.help_edit_button = None
        self.help_macro_button = None
        self.help_validate_button = None
        self.quick_edit_key_var = tk.StringVar(value="")
        self.quick_edit_value_var = tk.StringVar(value="")
        self.quick_edit_hint_var = tk.StringVar(value="Select an object field to edit directly.")
        self.quick_edit_key_combo = None
        self.quick_edit_value_entry = None
        self.quick_edit_apply_button = None
        self.quick_edit_open_button = None
        self.quick_edit_frame = None
        self.quick_edit_fields: List[str] = []
        self.resolved_text = None
        self.object_action_frame = None
        self.edit_object_button = None
        self.add_macro_button = None
        self.open_object_file_button = None
        self.copy_object_button = None
        self.paste_object_button = None
        self.delete_object_button = None
        self.move_up_button = None
        self.move_down_button = None
        self.file_browser_tree = None
        self.file_browser_item_paths: Dict[str, Path] = {}
        self.file_browser_path_items: Dict[Path, str] = {}
        self.file_browser_loaded_dirs: Set[Path] = set()
        self.file_browser_root: Optional[Path] = None
        self.file_browser_root_item: Optional[str] = None
        self.tree_error_button = None
        self.tree_warning_button = None
        self.tree_unsaved_button = None
        self.tree_missing_button = None
        self.tree_view_toggle_button = None
        self.selection_kind_badge = None
        self.selection_state_badge = None
        self.selection_source_badge = None
        self.selection_key_badges: List[object] = []
        self.selection_key_badge_actions: List[Optional[Tuple[str, object]]] = []
        self.help_state_badge = None
        self.help_summary_label = None
        self.editor_scrollbar = None
        self._editor_target_line_clear_job = None
        self._editor_update_job = None
        self._editor_tree_sync_job = None
        self._editor_mouse_interacting_until = 0.0
        self._search_update_job = None
        self._tree_filter_update_job = None
        self.editor_search_entry = None
        self.tree_search_entry = None
        self._editor_search_placeholder_visible = False
        self._tree_search_placeholder_visible = False
        self.object_tree_items: Dict[Tuple[Path, int, str, str], str] = {}
        self.linked_file_tree_items: Dict[Path, List[str]] = {}
        self.linked_file_item_by_object_key: Dict[Tuple[Path, int, str, str], str] = {}
        self.file_tree_items: Dict[Path, str] = {}
        self._editor_tree_highlight_item: Optional[str] = None
        self._suppress_tree_open_on_select = False
        self._last_editor_sync_location: Optional[Tuple[Path, int]] = None
        self.current_edit_linked_object_key: Optional[Tuple[Path, int, str, str]] = None
        self.editor_completion_popup = None
        self.editor_completion_listbox = None
        self.editor_completion_label_var = tk.StringVar(value="")
        self.editor_completion_candidates: List[str] = []
        self.editor_completion_range: Optional[Tuple[str, str]] = None
        self._editor_completion_should_open = False
        self._editor_completion_forced = False
        self.editor_macro_tooltip = None
        self.editor_macro_tooltip_label = None
        self._editor_macro_hover_job = None
        self._editor_macro_hover_token = None
        self._editor_macro_hover_event = None
        self.log_pane = None
        self.log_frame = None
        self.log_toggle_button = None
        self.log_text = None
        self.log_visible = False
        self._last_logged_status = ""
        self.copied_object_text: str = ""
        self.copied_object_kind: str = ""
        self.copied_object_top_level: bool = False

        self._configure_ui_style()
        self._build_ui()
        self.tree_view_mode_var.trace_add("write", self._schedule_tree_view_update)
        self.tree_view_mode_var.trace_add("write", self._on_tree_view_mode_changed)
        self.tree_filter_var.trace_add("write", self._schedule_tree_view_update)
        self.tree_sort_var.trace_add("write", self._schedule_tree_view_update)
        self.tree_search_var.trace_add("write", self._schedule_tree_view_update)
        self.tree_compact_var.trace_add("write", self._schedule_tree_view_update)
        self._update_tree_view_toggle_text()
        self.status_var.trace_add("write", self._on_status_message_changed)
        self._append_log_message(self.status_var.get())

        if initial_startup is not None:
            self._open_startup(initial_startup.resolve(), validate_now=False)

    def _open_online_tools(self) -> None:
        from tkinter import messagebox

        tk, ttk = self.tk, self.ttk
        dialog = tk.Toplevel(self.root)
        dialog.title("Online IOC Tools")
        dialog.transient(self.root)
        dialog.columnconfigure(1, weight=1)
        ttk.Label(dialog, text="IOC prefix").grid(row=0, column=0, padx=8, pady=8, sticky=tk.W)
        prefix_entry = ttk.Entry(dialog, textvariable=self.online_ioc_prefix_var, width=40)
        prefix_entry.grid(row=0, column=1, padx=8, pady=8, sticky=tk.EW)
        ttk.Label(dialog, text="SSH host (optional)").grid(row=1, column=0, padx=8, pady=8, sticky=tk.W)
        ttk.Entry(dialog, textvariable=self.online_ssh_host_var, width=40).grid(
            row=1, column=1, padx=8, pady=8, sticky=tk.EW
        )
        ttk.Label(
            dialog,
            text="Open the live IOC navigator in a separate window.\n"
                 "Select an IOC object there to open its tuning and diagnostic tools.",
            justify=tk.LEFT,
        ).grid(row=2, column=0, columnspan=2, padx=8, pady=8, sticky=tk.W)

        def launch(demo: bool = False) -> None:
            prefix = self.online_ioc_prefix_var.get().strip()
            if not demo and (not prefix or prefix.startswith("-")):
                messagebox.showerror("IOC prefix required", "Enter an IOC prefix, for example IOC:ECMC.", parent=dialog)
                return
            if self._launch_online_navigator(prefix, self.online_ssh_host_var.get().strip(), demo):
                dialog.destroy()

        buttons = ttk.Frame(dialog)
        buttons.grid(row=3, column=0, columnspan=2, padx=8, pady=8, sticky=tk.E)
        ttk.Button(buttons, text="Demo", command=lambda: launch(True)).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Open Navigator", command=launch).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side=tk.LEFT, padx=4)
        prefix_entry.focus_set()

    def _launch_online_navigator(self, prefix: str, ssh_host: str, demo: bool = False) -> bool:
        return self._launch_online_tool(
            "start_ioc.sh", ["--demo"] if demo else [prefix, ssh_host],
            "IOC navigator ({})".format("demo" if demo else prefix),
        )

    def _open_selected_online_tool(self, script: str, title: str) -> None:
        from tkinter import messagebox

        selected = self._selected_object_item()
        if selected is None:
            return
        obj = selected[1]
        details = dict(obj.details)
        is_sdo = script == "start_sdo.sh"
        tk, ttk = self.tk, self.ttk
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.transient(self.root)
        dialog.columnconfigure(1, weight=1)
        ttk.Label(dialog, text=obj.title, wraplength=460).grid(
            row=0, column=0, columnspan=2, padx=8, pady=8, sticky=tk.W
        )
        target_id = tk.StringVar(value=(
            str(obj.slave_id) if obj.slave_id is not None else details.get("SLAVE_ID", "")
        ) if is_sdo else details.get("AXIS_ID", ""))
        master_id = tk.StringVar(value=details.get("MASTER_ID", ""))
        fields = [("SSH host" if is_sdo else "IOC prefix",
                   self.online_ssh_host_var if is_sdo else self.online_ioc_prefix_var),
                  ("Slave position" if is_sdo else "Axis ID", target_id)]
        if is_sdo:
            fields.append(("EtherCAT master ID", master_id))
        for row, (label, variable) in enumerate(fields, 1):
            ttk.Label(dialog, text=label).grid(row=row, column=0, padx=8, pady=6, sticky=tk.W)
            ttk.Entry(dialog, textvariable=variable, width=40).grid(row=row, column=1, padx=8, pady=6, sticky=tk.EW)
        ttk.Label(dialog, text="Check the live target before opening the tool.").grid(
            row=4, column=0, columnspan=2, padx=8, pady=8, sticky=tk.W
        )

        def launch() -> None:
            connection = fields[0][1].get().strip()
            identifier = target_id.get().strip()
            master = master_id.get().strip()
            ids = [identifier, master] if is_sdo else [identifier]
            if not connection or connection.startswith("-") or any(
                not re.fullmatch(r"[0-9]+", value) for value in ids
            ):
                messagebox.showerror(
                    "Invalid online target",
                    "Enter a connection target and non-negative integer IDs.\n"
                    "Resolve any project macros before opening the tool.", parent=dialog,
                )
                return
            arguments = [connection, master, identifier] if is_sdo else [connection, identifier]
            if self._launch_online_tool(script, arguments, title):
                dialog.destroy()

        buttons = ttk.Frame(dialog)
        buttons.grid(row=5, column=0, columnspan=2, padx=8, pady=8, sticky=tk.E)
        ttk.Button(buttons, text="Open Tool", command=launch).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side=tk.LEFT, padx=4)

    def _launch_online_tool(self, script: str, arguments: List[str], title: str) -> bool:
        from tkinter import messagebox

        launcher = _repository_root() / "ecmc_cfg_tool" / script
        if not launcher.is_file():
            messagebox.showerror(
                "Online tools unavailable",
                "Initialize the online tools from the repository root:\n"
                "git submodule update --init --recursive",
                parent=self.root,
            )
            return False
        command = ["bash", str(launcher)] + arguments
        output = None
        try:
            # A file avoids blocking the child on a full output pipe.
            output = tempfile.TemporaryFile(mode="w+b")
            process = subprocess.Popen(command, cwd=str(launcher.parent), stdout=output, stderr=subprocess.STDOUT)
        except OSError as exc:
            if output is not None:
                output.close()
            messagebox.showerror("Online tools could not start", str(exc), parent=self.root)
            return False

        self.status_var.set("Started {}".format(title))

        def check_exit() -> None:
            return_code = process.poll()
            if return_code is None:
                self.root.after(500, check_exit)
                return
            output.seek(0)
            details = output.read(16000).decode("utf-8", errors="replace").strip()
            output.close()
            if return_code:
                self.status_var.set("{} exited with error {}".format(title, return_code))
                messagebox.showerror(
                    "Online tools exited with an error",
                    details or "Process exited with code {}".format(return_code),
                    parent=self.root,
                )

        self.root.after(500, check_exit)
        return True

    def _configure_ui_style(self) -> None:
        style = self.ttk.Style()
        try:
            if "clam" in style.theme_names():
                style.theme_use("clam")
        except Exception:
            pass

        self.root.configure(background="#f3efe7")
        style.configure(".", font=("Helvetica", 12))
        style.configure("Toolbar.TButton", padding=(8, 6))
        style.configure("ObjectAction.TButton", font=("Helvetica", 10), padding=(4, 2))
        style.configure("TreeChip.TButton", font=("Helvetica", 10, "bold"), padding=(8, 2), relief="flat")
        style.map("TreeChip.TButton", relief=[("pressed", "sunken")])
        style.configure("ErrorChip.TButton", background="#f8d7da", foreground="#8b1e2d")
        style.map(
            "ErrorChip.TButton",
            background=[("active", "#f3c2c8"), ("disabled", "#efe6e7")],
            foreground=[("disabled", "#a78a8f")],
        )
        style.configure("WarningChip.TButton", background="#fff0c2", foreground="#8a5a00")
        style.map(
            "WarningChip.TButton",
            background=[("active", "#fbe6a5"), ("disabled", "#f2ece0")],
            foreground=[("disabled", "#a99672")],
        )
        style.configure("UnsavedChip.TButton", background="#dcecff", foreground="#0b5cad")
        style.map(
            "UnsavedChip.TButton",
            background=[("active", "#c6e0ff"), ("disabled", "#e7edf4")],
            foreground=[("disabled", "#8ba0b5")],
        )
        style.configure("MissingChip.TButton", background="#eadcf7", foreground="#6e3ea3")
        style.map(
            "MissingChip.TButton",
            background=[("active", "#dec9f1"), ("disabled", "#efe8f4")],
            foreground=[("disabled", "#a294b3")],
        )
        style.configure("ViewToggle.TButton", font=("Helvetica", 10, "bold"), padding=(8, 2))
        style.configure("Section.TLabel", font=("Helvetica", 13, "bold"))
        style.configure("Muted.TLabel", foreground="#5f6a77")
        style.configure("HeaderNote.TLabel", foreground="#5f6a77", font=("Helvetica", 11))
        style.configure("PanelTitle.TLabel", font=("Helvetica", 12, "bold"), foreground="#23384d")
        style.configure("Hint.TLabel", foreground="#6a7280", font=("Helvetica", 10))
        style.configure("Treeview", rowheight=26)
        style.configure("Treeview.Heading", font=("Helvetica", 11, "bold"))
        style.map(
            "Treeview",
            background=[("selected", "#cfe0f6")],
            foreground=[("selected", "#1d2a35")],
        )
        style.configure("TNotebook", background="#f3efe7", tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", padding=(8, 5))

    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk

        top = ttk.Frame(self.root, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Startup", style="Section.TLabel").grid(row=0, column=0, sticky=tk.W)
        startup_entry = ttk.Entry(top, textvariable=self.startup_var, width=96)
        startup_entry.grid(row=0, column=1, sticky=tk.EW, padx=6)
        startup_entry.bind("<Return>", lambda _event: self._load_startup_from_entry())
        ttk.Button(top, text="Browse...", style="Toolbar.TButton", command=self._browse_startup).grid(row=0, column=2, padx=(0, 6))
        ttk.Button(top, text="Open", style="Toolbar.TButton", command=self._load_startup_from_entry).grid(row=0, column=3, padx=(0, 6))
        ttk.Button(top, text="Save File", style="Toolbar.TButton", command=self._save_current_file).grid(row=0, column=4, padx=(0, 6))
        ttk.Button(top, text="Save All", style="Toolbar.TButton", command=self._save_all_files).grid(row=0, column=5, padx=(0, 6))
        ttk.Button(top, text="Refresh", style="Toolbar.TButton", command=self._refresh_startup_tree).grid(row=0, column=6, padx=(0, 6))
        ttk.Button(top, text="Validate", style="Toolbar.TButton", command=self._validate_current_project).grid(row=0, column=7)
        self.log_toggle_button = ttk.Button(top, text="Results", style="Toolbar.TButton", command=self._show_latest_results)
        self.log_toggle_button.grid(row=0, column=8, padx=(6, 0))
        ttk.Button(top, text="Online Tools...", style="Toolbar.TButton", command=self._open_online_tools).grid(
            row=1, column=7, columnspan=2, padx=(6, 0), pady=(6, 0), sticky=tk.E
        )
        ttk.Label(top, textvariable=self.inventory_var, style="HeaderNote.TLabel").grid(row=1, column=1, sticky=tk.W, padx=6, pady=(6, 0))
        ttk.Button(top, text="New Startup...", style="Toolbar.TButton", command=self._new_startup).grid(
            row=1, column=2, columnspan=2, pady=(6, 0), sticky=tk.W
        )
        add_button = ttk.Menubutton(top, text="Add...", style="Toolbar.TButton")
        add_menu = tk.Menu(add_button, tearoff=0)
        for label, kind in [("Require", "require"), ("Slave", "slave"), ("Axis", "axis"),
                            ("Macro", "macro"), ("PLC", "plc")]:
            self._add_startup_menu_item(add_menu, label, kind)
        add_button.configure(menu=add_menu)
        add_button.grid(row=1, column=4, pady=(6, 0), sticky=tk.W)
        top.columnconfigure(1, weight=1)

        center = ttk.Panedwindow(self.root, orient=tk.VERTICAL)
        center.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        self.log_pane = center

        body = ttk.Panedwindow(center, orient=tk.HORIZONTAL)
        center.add(body, weight=5)

        left = ttk.Panedwindow(body, orient=tk.VERTICAL)
        right = ttk.Frame(body)
        body.add(left, weight=3)
        body.add(right, weight=5)

        object_frame = ttk.Frame(left)
        lower_left = ttk.Frame(left)
        left.add(object_frame, weight=3)
        left.add(lower_left, weight=2)

        object_header = ttk.Frame(object_frame)
        object_header.pack(fill=tk.X)
        ttk.Label(object_header, text="Objects", style="Section.TLabel").pack(side=tk.LEFT, anchor=tk.W)
        ttk.Label(object_header, textvariable=self.tree_overview_var, style="Muted.TLabel").pack(side=tk.RIGHT)
        overview_action_frame = ttk.Frame(object_frame)
        overview_action_frame.pack(fill=tk.X, pady=(2, 4))
        ttk.Label(overview_action_frame, text="Status", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self.tree_error_button = ttk.Button(
            overview_action_frame,
            textvariable=self.tree_error_var,
            style="ErrorChip.TButton",
            command=self._show_error_tree_items,
        )
        self.tree_error_button.pack(side=tk.LEFT)
        self.tree_warning_button = ttk.Button(
            overview_action_frame,
            textvariable=self.tree_warning_var,
            style="WarningChip.TButton",
            command=self._show_warning_tree_items,
        )
        self.tree_warning_button.pack(side=tk.LEFT, padx=(6, 0))
        self.tree_unsaved_button = ttk.Button(
            overview_action_frame,
            textvariable=self.tree_unsaved_var,
            style="UnsavedChip.TButton",
            command=self._show_unsaved_tree_items,
        )
        self.tree_unsaved_button.pack(side=tk.LEFT, padx=(6, 0))
        self.tree_missing_button = ttk.Button(
            overview_action_frame,
            textvariable=self.tree_missing_var,
            style="MissingChip.TButton",
            command=self._show_missing_tree_items,
        )
        self.tree_missing_button.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(
            overview_action_frame,
            text="Reset View",
            style="ObjectAction.TButton",
            command=self._reset_tree_view_controls,
        ).pack(side=tk.RIGHT)
        ttk.Button(
            overview_action_frame,
            text="Collapse All",
            style="ObjectAction.TButton",
            command=self._collapse_startup_tree,
        ).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(
            overview_action_frame,
            text="Expand Issues",
            style="ObjectAction.TButton",
            command=self._expand_issue_tree_nodes,
        ).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(
            overview_action_frame,
            text="Unsaved",
            style="ObjectAction.TButton",
            command=self._show_unsaved_tree_items,
        ).pack(side=tk.RIGHT, padx=(12, 0))
        ttk.Button(
            overview_action_frame,
            text="Issues",
            style="ObjectAction.TButton",
            command=self._show_issue_tree_items,
        ).pack(side=tk.RIGHT, padx=(6, 0))
        filter_frame = ttk.Frame(object_frame)
        filter_frame.pack(fill=tk.X, pady=(4, 4))
        ttk.Label(filter_frame, text="View", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        tree_view_combo = ttk.Combobox(
            filter_frame,
            textvariable=self.tree_view_mode_var,
            values=("Flow", "Objects"),
            state="readonly",
            width=8,
        )
        tree_view_combo.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(filter_frame, text="Show", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        tree_filter_combo = ttk.Combobox(
            filter_frame,
            textvariable=self.tree_filter_var,
            values=("All", "Slaves", "Axes", "PLCs", "Macros", "ECMC", "Errors", "Warnings", "Missing", "Issues", "Unsaved"),
            state="readonly",
            width=10,
        )
        tree_filter_combo.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(filter_frame, text="Sort", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        tree_sort_combo = ttk.Combobox(
            filter_frame,
            textvariable=self.tree_sort_var,
            values=("Flow", "Name", "ID"),
            state="readonly",
            width=7,
        )
        tree_sort_combo.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(filter_frame, text="Search", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        tree_search_entry = tk.Entry(filter_frame, textvariable=self.tree_search_var, width=24, relief=tk.FLAT, highlightthickness=1)
        tree_search_entry.pack(side=tk.LEFT)
        tree_search_entry.configure(highlightbackground="#d0cabf", highlightcolor="#8fb7e1")
        tree_search_entry.bind("<Return>", self._focus_first_tree_match)
        tree_search_entry.bind("<FocusIn>", self._on_tree_search_focus_in)
        tree_search_entry.bind("<FocusOut>", self._on_tree_search_focus_out)
        self.tree_search_entry = tree_search_entry
        self._set_tree_search_placeholder()
        ttk.Button(filter_frame, text="Clear", style="ObjectAction.TButton", command=lambda: self.tree_search_var.set("")).pack(
            side=tk.LEFT, padx=(6, 0)
        )
        ttk.Checkbutton(filter_frame, text="Compact", variable=self.tree_compact_var).pack(side=tk.RIGHT)
        ttk.Label(
            object_frame,
            text="Order: top to bottom • ▣ file • ↗ linked file • ≡ macros • badges: ● unsaved  ! error  ? warning  × missing",
            style="Muted.TLabel",
        ).pack(
            anchor=tk.W, pady=(0, 6)
        )
        self.startup_tree = ttk.Treeview(
            object_frame,
            columns=("summary",),
            show="tree headings",
            selectmode="extended",
        )
        self.startup_tree.heading("#0", text="Object", anchor=tk.W)
        self.startup_tree.heading("summary", text="Summary", anchor=tk.W)
        self.startup_tree.column("#0", width=330, stretch=True, anchor=tk.W)
        self.startup_tree.column("summary", width=330, stretch=True, anchor=tk.W)
        self.startup_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        object_scroll = ttk.Scrollbar(object_frame, orient=tk.VERTICAL, command=self.startup_tree.yview)
        object_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.startup_tree.configure(yscrollcommand=object_scroll.set)
        self._configure_startup_tree_tags()
        self.startup_tree.bind("<<TreeviewSelect>>", self._on_startup_tree_selected)
        self.startup_tree.bind("<Double-1>", self._edit_selected_tree_entry)
        self.startup_tree.bind("<Return>", self._edit_selected_tree_entry)
        self.startup_tree.bind("<Button-2>", self._on_startup_tree_right_click)
        self.startup_tree.bind("<Button-3>", self._on_startup_tree_right_click)
        self.startup_tree.bind("<Control-Button-1>", self._on_startup_tree_right_click)
        self.startup_tree.bind("<Control-c>", self._on_tree_copy, add="+")
        self.startup_tree.bind("<Control-v>", self._on_tree_paste, add="+")
        self.startup_tree.bind("<Command-c>", self._on_tree_copy, add="+")
        self.startup_tree.bind("<Command-v>", self._on_tree_paste, add="+")
        self.root.bind_all("<Escape>", self._on_escape, add="+")

        self.startup_menu = tk.Menu(self.root, tearoff=0)

        inspector_header = ttk.Frame(lower_left)
        inspector_header.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(inspector_header, text="Inspector", style="PanelTitle.TLabel").pack(side=tk.LEFT)
        ttk.Label(inspector_header, textvariable=self.object_action_hint_var, style="Hint.TLabel").pack(
            side=tk.RIGHT, fill=tk.X, expand=True, padx=(12, 0)
        )

        self.object_action_frame = ttk.Frame(lower_left)
        self.object_action_frame.pack(fill=tk.X, pady=(0, 8))
        self.edit_object_button = ttk.Button(
            self.object_action_frame,
            text="Edit",
            command=self._edit_selected_tree_entry,
            style="ObjectAction.TButton",
        )
        self.edit_object_button.pack(side=tk.LEFT)
        self.add_macro_button = ttk.Button(
            self.object_action_frame,
            text="Macro",
            command=self._add_inline_macro,
            style="ObjectAction.TButton",
        )
        self.add_macro_button.pack(side=tk.LEFT, padx=(6, 0))
        self.open_object_file_button = ttk.Button(
            self.object_action_frame,
            text="Open",
            command=self._open_selected_object_file,
            style="ObjectAction.TButton",
        )
        self.open_object_file_button.pack(side=tk.LEFT, padx=(6, 0))
        self.move_up_button = ttk.Button(
            self.object_action_frame,
            text="↑",
            command=self._move_selected_object_up,
            style="ObjectAction.TButton",
        )
        self.move_up_button.pack(side=tk.LEFT, padx=(6, 0))
        self.move_down_button = ttk.Button(
            self.object_action_frame,
            text="↓",
            command=self._move_selected_object_down,
            style="ObjectAction.TButton",
        )
        self.move_down_button.pack(side=tk.LEFT, padx=(6, 0))
        self.copy_object_button = ttk.Button(
            self.object_action_frame,
            text="Copy",
            command=self._copy_selected_object,
            style="ObjectAction.TButton",
        )
        self.copy_object_button.pack(side=tk.LEFT, padx=(6, 0))
        self.paste_object_button = ttk.Button(
            self.object_action_frame,
            text="Paste",
            command=self._paste_copied_object,
            style="ObjectAction.TButton",
        )
        self.paste_object_button.pack(side=tk.LEFT, padx=(6, 0))
        self.delete_object_button = ttk.Button(
            self.object_action_frame,
            text="Remove",
            command=self._remove_selected_object,
            style="ObjectAction.TButton",
        )
        self.delete_object_button.pack(side=tk.LEFT, padx=(6, 0))

        self.param_notebook = ttk.Notebook(lower_left)
        self.param_notebook.pack(fill=tk.BOTH, expand=True)

        param_frame = ttk.Frame(self.param_notebook, padding=(8, 8, 8, 8))
        self.param_notebook.add(param_frame, text="Details")
        ttk.Label(param_frame, textvariable=self.selection_header_var, style="PanelTitle.TLabel").pack(
            side=tk.TOP, anchor=tk.W, pady=(0, 6)
        )
        selection_badge_frame = ttk.Frame(param_frame)
        selection_badge_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
        self.selection_kind_badge = tk.Label(
            selection_badge_frame,
            text="Selection",
            padx=8,
            pady=2,
            background="#e8edf2",
            foreground="#425466",
        )
        self.selection_kind_badge.pack(side=tk.LEFT)
        self.selection_state_badge = tk.Label(
            selection_badge_frame,
            text="State",
            padx=8,
            pady=2,
            background="#eef3e8",
            foreground="#45603f",
        )
        self.selection_state_badge.pack(side=tk.LEFT, padx=(6, 0))
        self.selection_source_badge = tk.Label(
            selection_badge_frame,
            text="Source",
            padx=8,
            pady=2,
            background="#f2ede5",
            foreground="#6a5b4d",
        )
        self.selection_source_badge.pack(side=tk.LEFT, padx=(6, 0))
        selection_key_frame = ttk.Frame(param_frame)
        selection_key_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
        for index in range(4):
            badge = tk.Label(
                selection_key_frame,
                text="",
                padx=8,
                pady=2,
                background="#eef3e8",
                foreground="#45603f",
            )
            badge.pack(side=tk.LEFT, padx=(0 if index == 0 else 6, 0))
            badge.pack_forget()
            badge.bind("<Button-1>", lambda _event, badge_index=index: self._on_selection_key_badge_clicked(badge_index))
            self.selection_key_badges.append(badge)
            self.selection_key_badge_actions.append(None)
        param_tree_frame = ttk.Frame(param_frame)
        param_tree_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.param_tree = ttk.Treeview(param_tree_frame, columns=("value",), show="tree headings")
        self.param_tree.heading("#0", text="Parameter", anchor=tk.W)
        self.param_tree.heading("value", text="Value", anchor=tk.W)
        self.param_tree.column("#0", width=190, stretch=False, anchor=tk.W)
        self.param_tree.column("value", width=360, stretch=True, anchor=tk.W)
        self.param_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        param_scroll = ttk.Scrollbar(param_tree_frame, orient=tk.VERTICAL, command=self.param_tree.yview)
        param_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.param_tree.configure(yscrollcommand=param_scroll.set)
        self.param_tree.tag_configure("param-primary", foreground="#21384f", font=("Helvetica", 11, "bold"))
        self.param_tree.tag_configure("param-meta", foreground="#6a7280")
        self.param_tree.bind("<Double-1>", self._edit_selected_parameter)
        self.param_tree.bind("<Return>", self._edit_selected_parameter)
        self.param_tree.bind("<<TreeviewSelect>>", self._on_param_tree_selected)

        quick_edit_frame = ttk.Frame(param_frame, padding=(0, 2, 0, 0))
        self.quick_edit_frame = quick_edit_frame
        ttk.Label(quick_edit_frame, text="Field", style="Hint.TLabel").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        self.quick_edit_key_combo = ttk.Combobox(
            quick_edit_frame,
            textvariable=self.quick_edit_key_var,
            state="readonly",
            width=18,
        )
        self.quick_edit_key_combo.grid(row=0, column=1, sticky=tk.EW, padx=(0, 8))
        self.quick_edit_key_combo.bind("<<ComboboxSelected>>", self._on_quick_edit_field_changed)
        ttk.Label(quick_edit_frame, text="Value").grid(row=0, column=2, sticky=tk.W, padx=(0, 6))
        self.quick_edit_value_entry = ttk.Entry(quick_edit_frame, textvariable=self.quick_edit_value_var, width=24)
        self.quick_edit_value_entry.grid(row=0, column=3, sticky=tk.EW)
        self.quick_edit_value_entry.bind("<Return>", self._apply_quick_edit)
        self.quick_edit_open_button = ttk.Button(
            quick_edit_frame,
            text="Full Edit",
            command=self._edit_selected_object,
            style="ObjectAction.TButton",
        )
        self.quick_edit_open_button.grid(row=0, column=4, sticky=tk.W, padx=(8, 0))
        self.quick_edit_apply_button = ttk.Button(
            quick_edit_frame,
            text="Apply",
            command=self._apply_quick_edit,
            style="ObjectAction.TButton",
        )
        self.quick_edit_apply_button.grid(row=0, column=5, sticky=tk.E, padx=(8, 0))
        ttk.Label(quick_edit_frame, textvariable=self.quick_edit_hint_var, style="Muted.TLabel").grid(
            row=1, column=0, columnspan=6, sticky=tk.W, pady=(4, 0)
        )
        quick_edit_frame.columnconfigure(1, weight=1)
        quick_edit_frame.columnconfigure(3, weight=2)
        quick_edit_frame.pack_forget()

        context_frame = ttk.Frame(self.param_notebook, padding=(8, 8, 8, 8))
        self.param_notebook.add(context_frame, text="Context")
        context_header = ttk.Frame(context_frame)
        context_header.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(context_header, text="Context", style="PanelTitle.TLabel").pack(side=tk.LEFT)
        self.context_open_button = ttk.Button(
            context_header,
            text="Open",
            command=self._open_selected_object_file,
            style="ObjectAction.TButton",
        )
        self.context_open_button.pack(side=tk.RIGHT)
        self.context_macro_button = ttk.Button(
            context_header,
            text="Macro",
            command=self._add_inline_macro,
            style="ObjectAction.TButton",
        )
        self.context_macro_button.pack(side=tk.RIGHT, padx=(6, 0))
        self.context_edit_button = ttk.Button(
            context_header,
            text="Edit",
            command=self._edit_selected_object,
            style="ObjectAction.TButton",
        )
        self.context_edit_button.pack(side=tk.RIGHT, padx=(6, 0))
        self.context_tree = ttk.Treeview(context_frame, columns=("value",), show="tree headings")
        self.context_tree.heading("#0", text="Context", anchor=tk.W)
        self.context_tree.heading("value", text="Value", anchor=tk.W)
        self.context_tree.column("#0", width=180, stretch=False, anchor=tk.W)
        self.context_tree.column("value", width=360, stretch=True, anchor=tk.W)
        self.context_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        context_scroll = ttk.Scrollbar(context_frame, orient=tk.VERTICAL, command=self.context_tree.yview)
        context_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.context_tree.configure(yscrollcommand=context_scroll.set)
        self.context_tree.tag_configure("context-primary", foreground="#21384f", font=("Helvetica", 11, "bold"))
        self.context_tree.tag_configure("context-meta", foreground="#6a7280")
        self.context_tree.tag_configure("context-support", foreground="#35586d")

        resolved_frame = ttk.Frame(self.param_notebook)
        self.param_notebook.add(resolved_frame, text="Resolved")
        self.resolved_text = tk.Text(
            resolved_frame,
            wrap=tk.NONE,
            state=tk.DISABLED,
            relief=tk.FLAT,
            background="#faf7f0",
            foreground="#313131",
        )
        self.resolved_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        resolved_scroll = ttk.Scrollbar(resolved_frame, orient=tk.VERTICAL, command=self.resolved_text.yview)
        resolved_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.resolved_text.configure(yscrollcommand=resolved_scroll.set)

        help_frame = ttk.Frame(self.param_notebook, padding=(8, 8, 8, 8))
        self.param_notebook.add(help_frame, text="Help")
        help_header = ttk.Frame(help_frame)
        help_header.pack(fill=tk.X, pady=(0, 6))
        self.help_validate_button = ttk.Button(
            help_header,
            text="Validate",
            style="ObjectAction.TButton",
            command=self._validate_current_project,
        )
        self.help_validate_button.pack(side=tk.RIGHT)
        self.help_open_button = ttk.Button(
            help_header,
            text="Open",
            style="ObjectAction.TButton",
            command=self._open_selected_object_file,
        )
        self.help_open_button.pack(side=tk.RIGHT, padx=(6, 0))
        self.help_macro_button = ttk.Button(
            help_header,
            text="Macro",
            style="ObjectAction.TButton",
            command=self._add_inline_macro,
        )
        self.help_macro_button.pack(side=tk.RIGHT, padx=(6, 0))
        self.help_edit_button = ttk.Button(
            help_header,
            text="Edit",
            style="ObjectAction.TButton",
            command=self._edit_selected_object,
        )
        self.help_edit_button.pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Label(help_header, text="Suggestions", style="PanelTitle.TLabel").pack(side=tk.LEFT)
        self.help_state_badge = tk.Label(
            help_header,
            text="Info",
            padx=8,
            pady=2,
            background="#e8edf2",
            foreground="#425466",
        )
        self.help_state_badge.pack(side=tk.LEFT, padx=(10, 0))
        self.help_summary_label = ttk.Label(help_header, textvariable=self.help_summary_var, style="Muted.TLabel")
        self.help_summary_label.pack(side=tk.LEFT, padx=(8, 0))

        help_body = ttk.Panedwindow(help_frame, orient=tk.VERTICAL)
        help_body.pack(fill=tk.BOTH, expand=True)

        help_issues_frame = ttk.Frame(help_body)
        self.help_issue_tree = ttk.Treeview(
            help_issues_frame,
            columns=("severity", "message", "action"),
            show="headings",
            height=5,
        )
        self.help_issue_tree.heading("severity", text="Level", anchor=tk.W)
        self.help_issue_tree.heading("message", text="Problem", anchor=tk.W)
        self.help_issue_tree.heading("action", text="Action", anchor=tk.W)
        self.help_issue_tree.column("severity", width=75, stretch=False, anchor=tk.W)
        self.help_issue_tree.column("message", width=320, stretch=True, anchor=tk.W)
        self.help_issue_tree.column("action", width=100, stretch=False, anchor=tk.W)
        self.help_issue_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.help_issue_tree.bind("<Double-1>", self._open_selected_help_issue)
        self.help_issue_tree.bind("<Return>", self._open_selected_help_issue)
        help_issue_scroll = ttk.Scrollbar(help_issues_frame, orient=tk.VERTICAL, command=self.help_issue_tree.yview)
        help_issue_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.help_issue_tree.configure(yscrollcommand=help_issue_scroll.set)

        help_suggestions_frame = ttk.Frame(help_body)
        self.help_suggestion_list = tk.Listbox(
            help_suggestions_frame,
            exportselection=False,
            activestyle="none",
            height=6,
        )
        self.help_suggestion_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.help_suggestion_list.bind("<Double-1>", self._run_selected_help_suggestion)
        self.help_suggestion_list.bind("<Return>", self._run_selected_help_suggestion)
        help_suggestion_scroll = ttk.Scrollbar(
            help_suggestions_frame,
            orient=tk.VERTICAL,
            command=self.help_suggestion_list.yview,
        )
        help_suggestion_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.help_suggestion_list.configure(yscrollcommand=help_suggestion_scroll.set)

        help_body.add(help_issues_frame, weight=3)
        help_body.add(help_suggestions_frame, weight=2)

        file_browser_frame = ttk.Frame(self.param_notebook)
        self.param_notebook.add(file_browser_frame, text="Files")
        self.file_browser_tree = ttk.Treeview(file_browser_frame, columns=("type",), show="tree headings")
        self.file_browser_tree.heading("#0", text="Path", anchor=tk.W)
        self.file_browser_tree.heading("type", text="Type", anchor=tk.W)
        self.file_browser_tree.column("#0", width=280, stretch=True, anchor=tk.W)
        self.file_browser_tree.column("type", width=90, stretch=False, anchor=tk.W)
        self.file_browser_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        file_browser_scroll = ttk.Scrollbar(file_browser_frame, orient=tk.VERTICAL, command=self.file_browser_tree.yview)
        file_browser_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_browser_tree.configure(yscrollcommand=file_browser_scroll.set)
        self.file_browser_tree.bind("<<TreeviewSelect>>", self._on_file_browser_selected)
        self.file_browser_tree.bind("<Double-1>", self._on_file_browser_selected)
        self.file_browser_tree.bind("<<TreeviewOpen>>", self._on_file_browser_open)

        ttk.Label(right, text="Editor", style="Section.TLabel").pack(anchor=tk.W)
        editor_header = ttk.Frame(right)
        editor_header.pack(fill=tk.X, pady=(4, 4))
        ttk.Label(editor_header, textvariable=self.editor_file_var).pack(side=tk.LEFT)
        search_frame = ttk.Frame(editor_header)
        search_frame.pack(side=tk.RIGHT)
        ttk.Button(editor_header, text="Revert", command=self._reload_current_from_disk).pack(side=tk.RIGHT)
        ttk.Checkbutton(
            editor_header,
            text="Macro Hover",
            variable=self.editor_macro_hover_var,
            command=self._on_editor_assist_setting_changed,
        ).pack(side=tk.RIGHT, padx=(0, 8))
        ttk.Checkbutton(
            editor_header,
            text="EC Help",
            variable=self.editor_auto_complete_var,
            command=self._on_editor_assist_setting_changed,
        ).pack(side=tk.RIGHT, padx=(0, 8))
        ttk.Label(search_frame, text="Find", style="Muted.TLabel").pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(search_frame, text="Next", command=lambda: self._goto_search_match(forward=True)).pack(side=tk.RIGHT)
        ttk.Button(search_frame, text="Prev", command=lambda: self._goto_search_match(forward=False)).pack(
            side=tk.RIGHT, padx=(0, 4)
        )
        search_entry = tk.Entry(search_frame, textvariable=self.editor_search_var, width=26, relief=tk.FLAT, highlightthickness=1)
        search_entry.pack(side=tk.RIGHT, padx=(0, 6))
        search_entry.bind("<KeyRelease>", self._on_search_changed)
        search_entry.bind("<Return>", lambda _event: self._goto_search_match(forward=True))
        search_entry.bind("<FocusIn>", self._on_editor_search_focus_in)
        search_entry.bind("<FocusOut>", self._on_editor_search_focus_out)
        self.editor_search_entry = search_entry
        self._set_editor_search_placeholder()
        self.root.bind_all("<Control-f>", self._focus_editor_search, add="+")
        self.root.bind_all("<Control-Shift-S>", self._on_ctrl_shift_s, add="+")
        self.root.bind_all("<Command-Shift-S>", self._on_ctrl_shift_s, add="+")
        self.startup_tree.bind("<Delete>", self._on_tree_delete, add="+")
        self.startup_tree.bind("<BackSpace>", self._on_tree_delete, add="+")

        editor_body = ttk.Frame(right)
        editor_body.pack(fill=tk.BOTH, expand=True)
        self.editor_gutter = tk.Text(
            editor_body,
            width=5,
            padx=6,
            takefocus=0,
            wrap=tk.NONE,
            state=tk.DISABLED,
            background="#f4f1ea",
            foreground="#7a6f63",
            relief=tk.FLAT,
        )
        self.editor_gutter.pack(side=tk.LEFT, fill=tk.Y)

        self.editor_text = tk.Text(editor_body, wrap=tk.NONE, undo=True)
        self.editor_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.editor_scrollbar = ttk.Scrollbar(editor_body, orient=tk.VERTICAL, command=self._on_editor_scrollbar)
        self.editor_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        x_scroll = ttk.Scrollbar(right, orient=tk.HORIZONTAL, command=self.editor_text.xview)
        x_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.editor_text.configure(yscrollcommand=self._on_editor_yview, xscrollcommand=x_scroll.set)
        self.editor_text.tag_configure("current_line", background="#fff3bf")
        self.editor_text.tag_configure("tree_target_line", background="#9fd0ff", foreground="#10243a")
        self.editor_text.tag_configure("match_bracket", background="#d7ecff", foreground="#003b73")
        self.editor_text.tag_configure("search_match", background="#fff1a8")
        self.editor_text.tag_configure("search_current", background="#ffd166")
        self.editor_text.tag_configure("syntax_comment", foreground="#6b7280")
        self.editor_text.tag_configure("syntax_string", foreground="#0b7a75")
        self.editor_text.tag_configure("syntax_macro", foreground="#7c3aed")
        self.editor_text.tag_configure("syntax_keyword", foreground="#b45309")
        self.editor_text.tag_configure("syntax_number", foreground="#1d4ed8")
        self.editor_text.tag_configure("syntax_key", foreground="#047857")
        self.editor_gutter.tag_configure("tree_target_line", background="#c7e1ff", foreground="#17324d")
        self.editor_text.bind("<<Modified>>", self._on_editor_modified)
        self.editor_text.bind("<KeyRelease>", self._on_editor_cursor_changed, add="+")
        self.editor_text.bind("<Motion>", self._on_editor_mouse_motion, add="+")
        self.editor_text.bind("<Leave>", self._on_editor_mouse_leave, add="+")
        self.editor_text.bind("<ButtonPress-1>", self._on_editor_mouse_press, add="+")
        self.editor_text.bind("<ButtonPress-2>", self._on_editor_mouse_press, add="+")
        self.editor_text.bind("<ButtonPress-3>", self._on_editor_mouse_press, add="+")
        self.editor_text.bind("<ButtonRelease-1>", self._on_editor_clicked, add="+")
        self.editor_text.bind("<ButtonRelease-2>", self._on_editor_clicked, add="+")
        self.editor_text.bind("<ButtonRelease-3>", self._on_editor_clicked, add="+")
        self.editor_text.bind("<Control-space>", self._show_editor_completion_on_demand)
        self.editor_text.bind("<Tab>", self._on_editor_tab)
        self.editor_text.bind("<Shift-Tab>", self._unindent_selection)
        try:
            self.editor_text.bind("<ISO_Left_Tab>", self._unindent_selection)
        except Exception:
            pass
        self.editor_text.bind("<Down>", self._on_editor_completion_down, add="+")
        self.editor_text.bind("<Up>", self._on_editor_completion_up, add="+")
        self.editor_text.bind("<Return>", self._on_editor_completion_accept, add="+")
        self.editor_text.bind("<Escape>", self._on_editor_completion_escape, add="+")
        self.root.bind_all("<Control-s>", self._on_ctrl_s, add="+")
        self.root.bind_all("<Command-s>", self._on_ctrl_s, add="+")

        self.log_frame = ttk.Frame(center)
        log_header = ttk.Frame(self.log_frame, padding=(8, 6))
        log_header.pack(fill=tk.X)
        ttk.Label(log_header, text="Validation & Activity", style="Section.TLabel").pack(side=tk.LEFT)
        ttk.Label(log_header, textvariable=self.validation_summary_var).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(log_header, text="Clear", style="Toolbar.TButton", command=self._clear_activity_log).pack(side=tk.RIGHT)
        ttk.Button(log_header, text="Hide", style="Toolbar.TButton", command=self._hide_log_panel).pack(side=tk.RIGHT, padx=(0, 6))

        log_body = ttk.Panedwindow(self.log_frame, orient=tk.VERTICAL)
        log_body.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        validation_frame = ttk.Frame(log_body)
        ttk.Label(validation_frame, text="Validation", style="Section.TLabel").pack(anchor=tk.W, pady=(0, 4))
        issue_container = ttk.Frame(validation_frame)
        issue_container.pack(fill=tk.BOTH, expand=True)
        issue_tree = self.ttk.Treeview(
            issue_container,
            columns=("severity", "location", "message"),
            show="headings",
        )
        issue_tree.heading("severity", text="Severity", anchor=self.tk.W)
        issue_tree.heading("location", text="Location", anchor=self.tk.W)
        issue_tree.heading("message", text="Message", anchor=self.tk.W)
        issue_tree.column("severity", width=90, stretch=False, anchor=self.tk.W)
        issue_tree.column("location", width=240, stretch=False, anchor=self.tk.W)
        issue_tree.column("message", width=760, stretch=True, anchor=self.tk.W)
        issue_tree.pack(side=self.tk.LEFT, fill=self.tk.BOTH, expand=True)
        issue_tree.bind("<<TreeviewSelect>>", self._on_issue_selected)
        issue_tree.tag_configure("error", foreground="#8b0000")
        issue_tree.tag_configure("warning", foreground="#8a5a00")
        issue_tree.tag_configure("info", foreground="#005a9c")
        issue_scroll = self.ttk.Scrollbar(issue_container, orient=self.tk.VERTICAL, command=issue_tree.yview)
        issue_scroll.pack(side=self.tk.RIGHT, fill=self.tk.Y)
        issue_tree.configure(yscrollcommand=issue_scroll.set)
        self.validation_issue_tree = issue_tree

        activity_frame = ttk.Frame(log_body)
        ttk.Label(activity_frame, text="Activity", style="Section.TLabel").pack(anchor=tk.W, pady=(0, 4))
        activity_container = ttk.Frame(activity_frame)
        activity_container.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(
            activity_container,
            height=8,
            wrap=tk.WORD,
            state=tk.DISABLED,
            background="#f7f3eb",
            foreground="#313131",
            relief=tk.FLAT,
        )
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        activity_scroll = ttk.Scrollbar(activity_container, orient=tk.VERTICAL, command=self.log_text.yview)
        activity_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=activity_scroll.set)

        log_body.add(validation_frame, weight=3)
        log_body.add(activity_frame, weight=2)

        bottom = ttk.Frame(self.root, padding=(8, 4))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(bottom, textvariable=self.status_var).pack(side=tk.LEFT)
        ttk.Button(bottom, text="Quit", command=self.root.destroy).pack(side=tk.RIGHT)

    def _configure_startup_tree_tags(self) -> None:
        tag_styles = {
            "node-file": {"foreground": "#445063", "font": ("Helvetica", 12, "bold")},
            "node-category": {"foreground": "#506070", "font": ("Helvetica", 11, "bold")},
            "node-link": {"foreground": "#0b5cad"},
            "node-detail": {"foreground": "#485266"},
            "editor-current": {"background": "#d8e9ff"},
            "group-command": {"foreground": "#7a3e00", "font": ("Helvetica", 11, "bold")},
            "group-linked": {"foreground": "#005f73", "font": ("Helvetica", 11, "bold")},
            "status-dirty": {"background": "#eef5ff"},
            "status-warning": {"background": "#fff4d8"},
            "status-error": {"background": "#fde8e8"},
            "status-missing": {"background": "#fde8e8"},
            "kind-macro": {"foreground": "#7c3a8c"},
            "kind-require": {"foreground": "#8b5e00"},
            "kind-master": {"foreground": "#8a5300"},
            "kind-slave": {"foreground": "#9c4221"},
            "kind-slave_config": {"foreground": "#c77700"},
            "kind-apply_config": {"foreground": "#6d4c41"},
            "kind-axis": {"foreground": "#0b5cad"},
            "kind-configured_axis": {"foreground": "#1c78c0"},
            "kind-encoder": {"foreground": "#00796b"},
            "kind-plc": {"foreground": "#2e7d32"},
            "kind-plugin": {"foreground": "#6a1b9a"},
            "kind-datastorage": {"foreground": "#6d4c41"},
            "kind-component": {"foreground": "#ad1457"},
            "kind-ecsdo": {"foreground": "#c62828"},
            "kind-ecdataitem": {"foreground": "#00838f"},
            "kind-master_slave_sm": {"foreground": "#7b1fa2"},
            "kind-subst_config": {"foreground": "#5d4037"},
            "kind-pvt_controller": {"foreground": "#00695c"},
            "kind-lut": {"foreground": "#2e7d32"},
            "kind-plcvar_analog": {"foreground": "#558b2f"},
            "kind-plcvar_binary": {"foreground": "#33691e"},
            "kind-ecmc_command": {"foreground": "#5c6bc0"},
            "kind-record_update_rate": {"foreground": "#1565c0"},
            "kind-restore_record_update_rate": {"foreground": "#6d4c41"},
        }
        for tag_name, options in tag_styles.items():
            self.startup_tree.tag_configure(tag_name, **options)

    def _tree_tags_for_object(self, obj: StartupObject) -> Tuple[str, ...]:
        return ("node-object", "kind-{}".format(obj.kind))

    def _tree_object_symbol(self, kind: str) -> str:
        return {
            "require": "⇢",
            "master": "◇",
            "macro": "※",
            "slave": "◉",
            "slave_config": "◔",
            "apply_config": "⇣",
            "axis": "◎",
            "configured_axis": "◍",
            "encoder": "◌",
            "plc": "▤",
            "plugin": "◈",
            "datastorage": "▥",
            "component": "◆",
            "ecsdo": "◍",
            "ecdataitem": "◐",
            "master_slave_sm": "⇄",
            "subst_config": "▦",
            "pvt_controller": "◳",
            "lut": "▧",
            "plcvar_analog": "∿",
            "plcvar_binary": "⊙",
            "ecmc_command": "≣",
            "record_update_rate": "◷",
            "restore_record_update_rate": "◴",
        }.get(kind, "•")

    def _prefixed_tree_text(self, prefix: str, text: str) -> str:
        return "{} {}".format(prefix, text)

    def _tree_text_logical_name(self, text: str) -> str:
        for prefix in ("· ", "↗ ", "≡ ", "▣ "):
            if text.startswith(prefix):
                return text[len(prefix) :]
        return text

    def _schedule_tree_view_update(self, *_args) -> None:
        if self._tree_filter_update_job is not None:
            try:
                self.root.after_cancel(self._tree_filter_update_job)
            except Exception:
                pass
        self._tree_filter_update_job = self.root.after(80, self._apply_tree_view_update)

    def _apply_tree_view_update(self) -> None:
        self._tree_filter_update_job = None
        if self.startup_tree is None or self.latest_startup_tree is None:
            return
        startup_value = self.startup_var.get().strip()
        if not startup_value:
            return
        startup_path = Path(startup_value).expanduser().resolve()
        tree_state = self._capture_startup_tree_state()
        self._populate_startup_tree(startup_path, self.latest_startup_tree, tree_state=tree_state)

    def _on_tree_view_mode_changed(self, *_args) -> None:
        self._update_tree_view_toggle_text()

    def _tree_filter_kind(self) -> str:
        return self.tree_filter_var.get().strip().lower() or "all"

    def _update_tree_view_toggle_text(self) -> None:
        mode = self.tree_view_mode_var.get().strip().lower()
        self.tree_view_toggle_var.set("Show Objects" if mode == "flow" else "Show Flow")

    def _toggle_tree_view_mode(self) -> None:
        current = self.tree_view_mode_var.get().strip().lower()
        self.tree_view_mode_var.set("Objects" if current == "flow" else "Flow")

    def _tree_view_mode(self) -> str:
        return self.tree_view_mode_var.get().strip().lower() or "flow"

    def _tree_sort_mode(self) -> str:
        return self.tree_sort_var.get().strip().lower() or "flow"

    def _tree_search_query(self) -> str:
        if self._tree_search_placeholder_visible:
            return ""
        return self.tree_search_var.get().strip().lower()

    def _set_tree_search_placeholder(self) -> None:
        if self.tree_search_entry is None:
            return
        if self.tree_search_var.get().strip():
            return
        self._tree_search_placeholder_visible = True
        self.tree_search_var.set("Filter objects")
        self.tree_search_entry.configure(fg="#7a7a7a", highlightbackground="#d0cabf", highlightcolor="#c1b7a6")

    def _clear_tree_search_placeholder(self) -> None:
        if self.tree_search_entry is None or not self._tree_search_placeholder_visible:
            return
        self._tree_search_placeholder_visible = False
        self.tree_search_var.set("")
        self.tree_search_entry.configure(fg="#222222", highlightbackground="#d0cabf", highlightcolor="#8fb7e1")

    def _on_tree_search_focus_in(self, _event=None) -> None:
        self._clear_tree_search_placeholder()

    def _on_tree_search_focus_out(self, _event=None) -> None:
        if not self.tree_search_var.get().strip():
            self._set_tree_search_placeholder()

    def _tree_category_for_object(self, obj: StartupObject) -> str:
        if obj.kind in {"slave", "slave_config", "component", "ecsdo", "ecdataitem"}:
            return "Slaves"
        if obj.kind in {"axis", "configured_axis", "encoder", "master_slave_sm", "pvt_controller", "lut"}:
            return "Axes"
        if obj.kind in {"plc", "plcvar_analog", "plcvar_binary", "plugin", "datastorage"}:
            return "PLCs"
        if obj.kind in {"macro", "require", "record_update_rate", "restore_record_update_rate"}:
            return "Macros"
        if obj.kind == "ecmc_command":
            return "ECMC"
        return "Other"

    def _tree_filter_kind_match(self, obj: StartupObject, filter_kind: str) -> bool:
        if filter_kind == "all":
            return True
        if filter_kind == "slaves":
            return obj.kind in {"slave", "slave_config", "component", "ecsdo", "ecdataitem"}
        if filter_kind == "axes":
            return obj.kind in {"axis", "configured_axis", "encoder", "master_slave_sm", "pvt_controller", "lut"}
        if filter_kind == "plcs":
            return obj.kind in {"plc", "plcvar_analog", "plcvar_binary", "plugin", "datastorage"}
        if filter_kind == "macros":
            return obj.kind in {"macro", "require", "record_update_rate", "restore_record_update_rate"}
        if filter_kind == "ecmc":
            return obj.kind == "ecmc_command"
        return True

    def _tree_search_text_for_object(self, obj: StartupObject) -> str:
        parts = [obj.kind, obj.title, obj.summary, self._tree_summary_for_object(obj)]
        if obj.linked_file is not None:
            parts.append(self._relative_display(obj.linked_file))
        for key, value in obj.details:
            parts.append(str(key))
            parts.append(str(value))
        for key, value in obj.command_details:
            parts.append(str(key))
            parts.append(str(value))
        for key, value in obj.linked_file_details:
            parts.append(str(key))
            parts.append(str(value))
        return " ".join(part for part in parts if part).lower()

    def _object_matches_tree_view(
        self,
        obj: StartupObject,
        filter_kind: str,
        search_query: str,
        object_severity: str,
        source_dirty: bool,
        linked_dirty: bool,
        linked_missing: bool,
    ) -> bool:
        if filter_kind == "errors":
            if object_severity != "error":
                return False
        elif filter_kind == "warnings":
            if object_severity != "warning":
                return False
        elif filter_kind == "missing":
            if not linked_missing:
                return False
        elif filter_kind == "issues":
            if not (object_severity or linked_missing):
                return False
        elif filter_kind == "unsaved":
            if not (source_dirty or linked_dirty):
                return False
        elif not self._tree_filter_kind_match(obj, filter_kind):
            return False
        if not search_query:
            return True
        return search_query in self._tree_search_text_for_object(obj)

    def _tree_sort_value_for_object(self, obj: StartupObject, sort_mode: str) -> Tuple[object, ...]:
        if sort_mode == "name":
            return (obj.title.lower(), obj.line)
        if sort_mode == "id":
            detail_map = self._object_detail_map(obj)
            for key in (
                "SLAVE_ID",
                "AXIS_ID",
                "PLC_ID",
                "ENC_SID",
                "COMP_S_ID",
                "PLUGIN_ID",
                "DS_ID",
                "LUT_ID",
            ):
                parsed = _parse_int_value(str(detail_map.get(key, "")))
                if parsed is not None:
                    return (0, parsed, obj.title.lower(), obj.line)
            return (1, obj.title.lower(), obj.line)
        return (obj.line,)

    def _tree_category_summary_text(self, count: int, errors: int, warnings: int, dirty: int, missing: int) -> str:
        parts = ["{} object(s)".format(count)]
        if errors:
            parts.append("{} err".format(errors))
        if warnings:
            parts.append("{} warn".format(warnings))
        if dirty:
            parts.append("{} dirty".format(dirty))
        if missing:
            parts.append("{} missing".format(missing))
        return " • ".join(parts)

    def _focus_first_tree_match(self, _event=None) -> str:
        if self.startup_tree is None:
            return "break"

        def iter_items(parent: str = ""):
            for item_id in self.startup_tree.get_children(parent):
                yield item_id
                yield from iter_items(item_id)

        for item_id in iter_items(""):
            entry = self.startup_item_map.get(item_id)
            if entry is None:
                continue
            if entry[0] not in {"object", "linked-file", "detail", "linked-detail"}:
                continue
            self.startup_tree.selection_set(item_id)
            self.startup_tree.focus(item_id)
            self.startup_tree.see(item_id)
            self._on_startup_tree_selected()
            break
        return "break"

    def _iter_startup_tree_items(self, parent: str = ""):
        if self.startup_tree is None:
            return
        for item_id in self.startup_tree.get_children(parent):
            yield item_id
            yield from self._iter_startup_tree_items(item_id)

    def _reset_tree_view_controls(self) -> None:
        self.tree_view_mode_var.set("Flow")
        self.tree_filter_var.set("All")
        self.tree_sort_var.set("Flow")
        self.tree_search_var.set("")
        self.tree_compact_var.set(False)

    def _show_issue_tree_items(self) -> None:
        self.tree_view_mode_var.set("Objects")
        self.tree_filter_var.set("Issues")
        self.tree_search_var.set("")
        self.tree_compact_var.set(True)

    def _show_error_tree_items(self) -> None:
        self.tree_view_mode_var.set("Objects")
        self.tree_filter_var.set("Errors")
        self.tree_search_var.set("")
        self.tree_compact_var.set(True)

    def _show_warning_tree_items(self) -> None:
        self.tree_view_mode_var.set("Objects")
        self.tree_filter_var.set("Warnings")
        self.tree_search_var.set("")
        self.tree_compact_var.set(True)

    def _show_unsaved_tree_items(self) -> None:
        self.tree_view_mode_var.set("Objects")
        self.tree_filter_var.set("Unsaved")
        self.tree_search_var.set("")
        self.tree_compact_var.set(True)

    def _show_missing_tree_items(self) -> None:
        self.tree_view_mode_var.set("Objects")
        self.tree_filter_var.set("Missing")
        self.tree_search_var.set("")
        self.tree_compact_var.set(True)

    def _collapse_startup_tree(self) -> None:
        if self.startup_tree is None:
            return
        for item_id in self._iter_startup_tree_items(""):
            self.startup_tree.item(item_id, open=False)

    def _expand_issue_tree_nodes(self) -> None:
        if self.startup_tree is None:
            return
        issue_tags = {"status-error", "status-warning", "status-missing"}
        for item_id in self._iter_startup_tree_items(""):
            tags = set(self.startup_tree.item(item_id, "tags") or ())
            if tags & issue_tags:
                current = item_id
                while current:
                    self.startup_tree.item(current, open=True)
                    current = self.startup_tree.parent(current)

    def _tree_summary_for_object(self, obj: StartupObject) -> str:
        detail_map = self._object_detail_map(obj)
        summary_pairs: List[Tuple[str, str]] = []

        def add_pair(key: str, value: Optional[str]) -> None:
            cleaned = str(value or "").strip()
            if cleaned:
                summary_pairs.append((key, cleaned))

        if obj.kind == "require":
            add_pair("module", detail_map.get("MODULE"))
            add_pair("version", detail_map.get("VERSION"))
        elif obj.kind == "macro":
            add_pair("value", detail_map.get("VALUE"))
        elif obj.kind == "slave":
            add_pair("id", detail_map.get("SLAVE_ID"))
            add_pair("hw", detail_map.get("HW_DESC"))
        elif obj.kind == "slave_config":
            add_pair("config", detail_map.get("CONFIG") or detail_map.get("LOCAL_CONFIG"))
            add_pair("slave", detail_map.get("SLAVE_ID"))
        elif obj.kind == "axis":
            add_pair("name", detail_map.get("AX_NAME"))
            add_pair("id", detail_map.get("AXIS_ID"))
            add_pair("file", detail_map.get("FILE"))
        elif obj.kind == "configured_axis":
            add_pair("config", detail_map.get("CONFIG"))
            add_pair("dev", detail_map.get("DEV"))
        elif obj.kind == "encoder":
            add_pair("file", detail_map.get("FILE"))
            add_pair("enc", detail_map.get("ENC_SID"))
        elif obj.kind == "plc":
            add_pair("plc", detail_map.get("PLC_ID"))
            add_pair("file", detail_map.get("FILE"))
        elif obj.kind == "master_slave_sm":
            add_pair("name", detail_map.get("NAME"))
            add_pair("master", detail_map.get("MST_GRP_NAME"))
            add_pair("slave", detail_map.get("SLV_GRP_NAME"))
        elif obj.kind == "subst_config":
            add_pair("file", detail_map.get("FILE"))
        elif obj.kind == "apply_config":
            add_pair("state", "bus apply")
        elif obj.kind == "pvt_controller":
            add_pair("trg", detail_map.get("TRG_EC_ENTRY"))
            add_pair("axes", detail_map.get("NAXES"))
        elif obj.kind == "lut":
            add_pair("lut", detail_map.get("LUT_ID"))
            add_pair("file", detail_map.get("FILE"))
        elif obj.kind == "component":
            add_pair("comp", detail_map.get("COMP"))
            add_pair("slave", detail_map.get("COMP_S_ID"))
            add_pair("ch", detail_map.get("CH_ID"))
        elif obj.kind == "plugin":
            add_pair("plugin", detail_map.get("PLUGIN_ID"))
            add_pair("file", detail_map.get("FILE"))
        elif obj.kind == "datastorage":
            add_pair("ds", detail_map.get("DS_ID"))
            add_pair("size", detail_map.get("DS_SIZE"))
        elif obj.kind == "ecsdo":
            add_pair("slave", detail_map.get("SLAVE_ID"))
            add_pair("idx", detail_map.get("INDEX"))
            add_pair("sub", detail_map.get("SUBINDEX"))
        elif obj.kind == "ecdataitem":
            add_pair("slave", detail_map.get("STRT_ENTRY_S_ID"))
            add_pair("entry", detail_map.get("STRT_ENTRY_NAME"))
        elif obj.kind in {"plcvar_analog", "plcvar_binary"}:
            add_pair("rec", detail_map.get("REC_NAME"))
            add_pair("asyn", detail_map.get("ASYN_NAME"))
        elif obj.kind == "ecmc_command":
            add_pair("cmd", detail_map.get("COMMAND") or detail_map.get("EXPANDED_COMMAND"))
        elif obj.kind == "record_update_rate":
            add_pair("rate", detail_map.get("RATE_MS"))

        if not summary_pairs and obj.linked_file is not None:
            add_pair("file", self._relative_display(obj.linked_file))
        if not summary_pairs:
            return obj.summary

        display_parts: List[str] = []
        for key, value in summary_pairs[:3]:
            trimmed = value
            if len(trimmed) > 44:
                trimmed = trimmed[:41] + "..."
            display_parts.append("{}={}".format(key, trimmed))
        return "  |  ".join(display_parts)

    def _selection_header_text(self, entry: Optional[Tuple[str, object]]) -> str:
        if entry is None:
            return "No object selected"
        entry_type, payload = entry
        if entry_type == "file":
            return "File | {}".format(self._relative_display(payload.path))
        if entry_type == "category-group":
            file_path, category, count = payload
            return "Group | {} | {} | {} object(s)".format(category, self._relative_display(file_path), count)
        obj = payload
        parts = [obj.kind.upper(), obj.title]
        summary = self._tree_summary_for_object(obj)
        if summary:
            parts.append(summary)
        return " | ".join(parts)

    def _path_is_dirty(self, path: Optional[Path]) -> bool:
        if path is None:
            return False
        resolved = path.resolve()
        if resolved not in self.file_buffers:
            return False
        buffered = self.file_buffers[resolved]
        if not resolved.exists():
            return bool(buffered)
        return _read_text(resolved) != buffered

    def _configure_badge(self, widget, text: str, tone: str) -> None:
        if widget is None:
            return
        palette = {
            "neutral": ("#e8edf2", "#425466"),
            "ok": ("#e6f3e6", "#2f5e34"),
            "info": ("#e5effc", "#1f4f85"),
            "warning": ("#fff1d6", "#8a5a00"),
            "error": ("#f9d9dd", "#8b1e2d"),
            "dirty": ("#ddeafe", "#0b5cad"),
            "missing": ("#ecdef9", "#6e3ea3"),
        }
        background, foreground = palette.get(tone, palette["neutral"])
        widget.configure(text=text, background=background, foreground=foreground)

    def _entry_badge_snapshot(self, entry: Optional[Tuple[str, object]]) -> Tuple[str, str, str, str, str]:
        if entry is None:
            editor_target = self._relative_display(self.current_edit_path) if self.current_edit_path is not None else "No file open"
            return ("None", "neutral", "No selection", "neutral", editor_target)

        entry_type, payload = entry
        issues = self._issues_for_entry(entry)
        error_count = sum(1 for issue in issues if issue.severity == "error")
        warning_count = sum(1 for issue in issues if issue.severity == "warning")
        dirty = False
        missing = False

        if entry_type == "file":
            source_text = self._relative_display(payload.path)
            kind_text = "FILE"
            dirty = self._path_is_dirty(payload.path)
        elif entry_type == "category-group":
            file_path, category, _count = payload
            source_text = self._relative_display(file_path)
            kind_text = category.upper()
        else:
            obj = payload
            kind_text = obj.kind.upper()
            source_text = "{}:{}".format(self._relative_display(obj.source), obj.line)
            dirty = self._path_is_dirty(obj.source) or self._path_is_dirty(obj.linked_file)
            missing = bool(obj.linked_file is not None and not obj.linked_file.exists())

        state_parts: List[str] = []
        tone = "ok"
        if error_count:
            state_parts.append("{} error{}".format(error_count, "" if error_count == 1 else "s"))
            tone = "error"
        elif warning_count:
            state_parts.append("{} warning{}".format(warning_count, "" if warning_count == 1 else "s"))
            tone = "warning"
        elif dirty:
            state_parts.append("Unsaved")
            tone = "dirty"
        elif missing:
            state_parts.append("Missing file")
            tone = "missing"
        else:
            state_parts.append("OK")
            tone = "ok"

        if dirty and "Unsaved" not in state_parts:
            state_parts.append("Unsaved")
        if missing and "Missing file" not in state_parts:
            state_parts.append("Missing file")
            if tone == "ok":
                tone = "missing"
        return (kind_text, "info", " • ".join(state_parts), tone, source_text)

    def _update_selection_badges(self, entry: Optional[Tuple[str, object]]) -> None:
        kind_text, kind_tone, state_text, state_tone, source_text = self._entry_badge_snapshot(entry)
        self._configure_badge(self.selection_kind_badge, kind_text, kind_tone)
        self._configure_badge(self.selection_state_badge, state_text, state_tone)
        self._configure_badge(self.selection_source_badge, source_text, "neutral")
        self._update_selection_key_badges(entry)

    def _selection_key_badge_specs(
        self, entry: Optional[Tuple[str, object]]
    ) -> List[Tuple[str, str, Optional[Tuple[str, object]]]]:
        if entry is None:
            return []
        entry_type, payload = entry
        if entry_type == "file":
            return [("Objects: {}".format(len(payload.objects)), "info", None)]
        if entry_type == "category-group":
            file_path, category, count = payload
            return [
                ("Category: {}".format(category), "info", None),
                ("Count: {}".format(count), "neutral", None),
            ]
        if not isinstance(payload, StartupObject):
            return []

        obj = payload
        detail_map = self._object_detail_map(obj)
        specs: List[Tuple[str, str, Optional[Tuple[str, object]]]] = []

        def add_spec(label: str, value: str, tone: str = "info", action: Optional[Tuple[str, object]] = None) -> None:
            cleaned = str(value).strip()
            if not cleaned:
                return
            display = cleaned
            if len(display) > 34:
                display = display[:31] + "..."
            text = "{}: {}".format(label, display)
            if text not in {existing for existing, _tone, _action in specs}:
                specs.append((text, tone, action))

        priority_keys = [
            ("HW_DESC", "HW", "neutral", None),
            ("SLAVE_ID", "Slave", "info", ("jump_slave", obj.slave_id)),
            ("Parent Slave", "Slave", "info", ("jump_slave", obj.parent_slave_id)),
            ("AXIS_ID", "Axis", "info", ("jump_axis", detail_map.get("AXIS_ID", ""))),
            ("AX_NAME", "Name", "info", None),
            ("ENC_SID", "Enc", "info", None),
            ("PLC_ID", "PLC", "info", ("jump_plc", detail_map.get("PLC_ID", ""))),
            ("COMP", "Comp", "neutral", ("edit_component", obj) if obj.kind == "component" else None),
            ("CH_ID", "Ch", "info", None),
            ("RATE_MS", "Rate", "info", None),
            ("MODULE", "Module", "neutral", None),
            ("COMMAND", "Cmd", "neutral", None),
            ("CONFIG", "Config", "neutral", None),
            ("LOCAL_CONFIG", "Local", "neutral", None),
            ("LUT_ID", "LUT", "info", None),
            ("DS_ID", "DS", "info", None),
        ]
        for key, label, tone, action in priority_keys:
            add_spec(label, detail_map.get(key, ""), tone, action)

        if obj.linked_file is not None:
            add_spec("File", self._relative_display(obj.linked_file), "neutral", ("open_linked", obj))
        elif "FILE" in detail_map:
            add_spec("File", detail_map.get("FILE", ""), "neutral", None)
        return specs[:4]

    def _update_selection_key_badges(self, entry: Optional[Tuple[str, object]]) -> None:
        specs = self._selection_key_badge_specs(entry)
        for index, widget in enumerate(self.selection_key_badges):
            if index < len(specs):
                text, tone, action = specs[index]
                self._configure_badge(widget, text, tone)
                if action is not None:
                    widget.configure(relief="raised", borderwidth=1)
                else:
                    widget.configure(relief="flat", borderwidth=0)
                widget.configure(cursor="hand2" if action is not None else "")
                self.selection_key_badge_actions[index] = action
                if not widget.winfo_manager():
                    widget.pack(side=self.tk.LEFT, padx=(0 if index == 0 else 6, 0))
            elif widget.winfo_manager():
                widget.pack_forget()
                widget.configure(relief="flat", borderwidth=0)
                widget.configure(cursor="")
                self.selection_key_badge_actions[index] = None

    def _on_selection_key_badge_clicked(self, index: int) -> str:
        if index < 0 or index >= len(self.selection_key_badge_actions):
            return "break"
        action = self.selection_key_badge_actions[index]
        if action is None:
            return "break"
        action_name, payload = action
        if action_name == "open_linked" and isinstance(payload, StartupObject):
            self._open_file_in_editor(payload.linked_file, linked_object_key=self._object_tree_key(payload))
            return "break"
        if action_name == "jump_slave":
            entry = self._selected_startup_entry()
            if entry is None or not isinstance(payload, int):
                return "break"
            entry_type, current_payload = entry
            if entry_type == "file" or not isinstance(current_payload, StartupObject):
                return "break"
            slave_obj = self._find_slave_object(current_payload.source, payload)
            if slave_obj is None:
                return "break"
            self._select_tree_object(slave_obj)
            return "break"
        if action_name == "jump_axis":
            entry = self._selected_startup_entry()
            if entry is None or not isinstance(payload, str):
                return "break"
            entry_type, current_payload = entry
            if entry_type == "file" or not isinstance(current_payload, StartupObject):
                return "break"
            axis_obj = self._find_axis_object(current_payload.source, payload)
            if axis_obj is None:
                return "break"
            self._select_tree_object(axis_obj)
            return "break"
        if action_name == "jump_plc":
            entry = self._selected_startup_entry()
            if entry is None or not isinstance(payload, str):
                return "break"
            entry_type, current_payload = entry
            if entry_type == "file" or not isinstance(current_payload, StartupObject):
                return "break"
            plc_obj = self._find_plc_object(current_payload.source, payload)
            if plc_obj is None:
                return "break"
            self._select_tree_object(plc_obj)
            return "break"
        if action_name == "edit_component" and isinstance(payload, StartupObject):
            if self._select_tree_object(payload):
                self._edit_selected_object()
        return "break"

    def _update_help_header(self, entry: Optional[Tuple[str, object]]) -> None:
        issues = self._issues_for_entry(entry)
        error_count = sum(1 for issue in issues if issue.severity == "error")
        warning_count = sum(1 for issue in issues if issue.severity == "warning")
        suggestions = self._help_suggestions_for_entry(entry)
        if error_count:
            self._configure_badge(self.help_state_badge, "{} error{}".format(error_count, "" if error_count == 1 else "s"), "error")
            self.help_summary_var.set("Fix the errors below first. Double-click a problem to jump to source.")
        elif warning_count:
            self._configure_badge(self.help_state_badge, "{} warning{}".format(warning_count, "" if warning_count == 1 else "s"), "warning")
            self.help_summary_var.set("Review warnings and suggestions below before saving.")
        elif entry is None:
            self._configure_badge(self.help_state_badge, "Info", "neutral")
            self.help_summary_var.set("Select an object to see targeted problems and suggestions.")
        else:
            self._configure_badge(self.help_state_badge, "OK", "ok")
            self.help_summary_var.set("{} suggestion{}".format(len(suggestions), "" if len(suggestions) == 1 else "s"))

    def _status_rank(self, severity: str) -> int:
        return {"error": 2, "warning": 1}.get(severity, 0)

    def _worst_status(self, left: str, right: str) -> str:
        return left if self._status_rank(left) >= self._status_rank(right) else right

    def _tree_status_badge(self, severity: str = "", dirty: bool = False, missing: bool = False) -> str:
        markers: List[str] = []
        if missing:
            markers.append("×")
        if severity == "error":
            markers.append("!")
        elif severity == "warning":
            markers.append("?")
        if dirty:
            markers.append("●")
        return "[{}] ".format("".join(markers)) if markers else ""

    def _tree_status_tags(self, severity: str = "", dirty: bool = False, missing: bool = False) -> Tuple[str, ...]:
        tags: List[str] = []
        if missing:
            tags.append("status-missing")
        if severity == "error":
            tags.append("status-error")
        elif severity == "warning":
            tags.append("status-warning")
        if dirty:
            tags.append("status-dirty")
        return tuple(tags)

    def _object_tree_key(self, obj: StartupObject) -> Tuple[Path, int, str, str]:
        return (obj.source.resolve(), obj.line, obj.kind, obj.title)

    def _tree_label_for_object(self, obj: StartupObject, flow_index: Optional[int]) -> str:
        title = self._prefixed_tree_text(self._tree_object_symbol(obj.kind), obj.title)
        if flow_index is None:
            return title
        return "{:02d} ↓ {}".format(flow_index, title)

    def _on_editor_scrollbar(self, *args) -> None:
        self.editor_text.yview(*args)
        self.editor_gutter.yview(*args)

    def _on_editor_yview(self, first: str, last: str) -> None:
        if self.editor_scrollbar is not None:
            self.editor_scrollbar.set(first, last)
        self.editor_gutter.yview_moveto(first)

    def _focus_editor_search(self, _event=None) -> str:
        if self.editor_search_entry is not None:
            self.editor_search_entry.focus_set()
            if self._editor_search_placeholder_visible:
                self._clear_editor_search_placeholder()
            self.editor_search_entry.selection_range(0, "end")
        return "break"

    def _set_editor_search_placeholder(self) -> None:
        if self.editor_search_entry is None:
            return
        if self.editor_search_var.get().strip():
            return
        self._editor_search_placeholder_visible = True
        self.editor_search_var.set("Find in current file")
        self.editor_search_entry.configure(fg="#7a7a7a", highlightbackground="#d0cabf", highlightcolor="#c1b7a6")

    def _clear_editor_search_placeholder(self) -> None:
        if self.editor_search_entry is None or not self._editor_search_placeholder_visible:
            return
        self._editor_search_placeholder_visible = False
        self.editor_search_var.set("")
        self.editor_search_entry.configure(fg="#222222", highlightbackground="#d0cabf", highlightcolor="#8fb7e1")

    def _effective_editor_search_query(self) -> str:
        if self._editor_search_placeholder_visible:
            return ""
        return self.editor_search_var.get().strip()

    def _on_editor_search_focus_in(self, _event=None) -> None:
        self._clear_editor_search_placeholder()

    def _on_editor_search_focus_out(self, _event=None) -> None:
        if not self.editor_search_var.get().strip():
            self._set_editor_search_placeholder()

    def _on_ctrl_shift_s(self, _event=None) -> str:
        self._save_all_files()
        return "break"

    def _on_tree_delete(self, _event=None) -> str:
        self._remove_selected_object()
        return "break"

    def _on_editor_assist_setting_changed(self) -> None:
        if not self.editor_macro_hover_var.get():
            self._hide_editor_macro_tooltip()
        if not self.editor_auto_complete_var.get():
            self._hide_editor_completion()
        self._schedule_editor_update()

    def _show_combobox_dropdown(self, combobox) -> None:
        try:
            combobox.tk.call("ttk::combobox::Post", str(combobox))
        except Exception:
            try:
                combobox.event_generate("<Down>")
            except Exception:
                pass

    def _hide_combobox_dropdown(self, combobox) -> None:
        try:
            combobox.tk.call("ttk::combobox::Unpost", str(combobox))
        except Exception:
            pass

    def _enable_combobox_filter(self, combobox, values: List[str], auto_post: bool = False) -> None:
        all_values = list(values)

        def refresh(_event=None, should_post: bool = False) -> None:
            current = combobox.get().strip().lower()
            if not current:
                filtered = all_values
            else:
                startswith_matches = [value for value in all_values if value.lower().startswith(current)]
                contains_matches = [
                    value for value in all_values if current in value.lower() and value not in startswith_matches
                ]
                filtered = startswith_matches + contains_matches
            combobox.configure(values=filtered)
            if auto_post and should_post and combobox.focus_get() == combobox and filtered:
                combobox.after_idle(lambda: self._show_combobox_dropdown(combobox))
            elif not filtered:
                self._hide_combobox_dropdown(combobox)

        def on_button_press(_event=None) -> None:
            refresh()
            if auto_post:
                combobox.after_idle(lambda: self._show_combobox_dropdown(combobox))

        def on_key_release(event=None) -> None:
            keysym = getattr(event, "keysym", "")
            if keysym in {"Up", "Down", "Return", "Escape", "Tab"}:
                return
            refresh(should_post=True)

        combobox.bind("<KeyRelease>", on_key_release, add="+")
        combobox.bind("<FocusIn>", refresh, add="+")
        combobox.bind("<ButtonPress-1>", on_button_press, add="+")
        combobox.bind("<FocusOut>", lambda _event: self._hide_combobox_dropdown(combobox), add="+")

    def _create_filtered_value_picker(self, parent, variable, values: List[str], width: int = 48, height: int = 8):
        tk = self.tk
        ttk = self.ttk

        frame = ttk.Frame(parent)
        entry = ttk.Entry(frame, textvariable=variable, width=width)
        entry.grid(row=0, column=0, sticky=tk.EW)

        list_frame = ttk.Frame(frame)
        list_frame.grid(row=1, column=0, sticky=tk.NSEW, pady=(4, 0))

        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL)
        listbox = tk.Listbox(
            list_frame,
            exportselection=False,
            height=height,
            activestyle="none",
        )
        listbox.grid(row=0, column=0, sticky=tk.NSEW)
        scrollbar.grid(row=0, column=1, sticky=tk.NS)
        listbox.configure(yscrollcommand=scrollbar.set)
        scrollbar.configure(command=listbox.yview)

        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        all_values = list(dict.fromkeys(str(value) for value in values if str(value).strip()))
        current_value = variable.get().strip()
        if current_value and current_value not in all_values:
            all_values.append(current_value)

        def filtered_values() -> List[str]:
            current = variable.get().strip().lower()
            if not current:
                return all_values
            startswith_matches = [value for value in all_values if value.lower().startswith(current)]
            contains_matches = [
                value for value in all_values if current in value.lower() and value not in startswith_matches
            ]
            return startswith_matches + contains_matches

        def populate(preferred: Optional[str] = None) -> None:
            filtered = filtered_values()
            current_selection = preferred
            selection = listbox.curselection()
            if not current_selection and selection:
                current_selection = str(listbox.get(selection[0]))
            listbox.delete(0, tk.END)
            for value in filtered:
                listbox.insert(tk.END, value)
            if not filtered:
                return
            target_value = current_selection or variable.get().strip()
            if target_value in filtered:
                index = filtered.index(target_value)
            else:
                index = 0
            listbox.selection_clear(0, tk.END)
            listbox.selection_set(index)
            listbox.activate(index)
            listbox.see(index)

        def choose_selected(_event=None) -> str:
            selection = listbox.curselection()
            if not selection:
                return "break"
            value = str(listbox.get(selection[0]))
            variable.set(value)
            entry.focus_set()
            entry.icursor(tk.END)
            populate(preferred=value)
            return "break"

        def move_selection(offset: int) -> str:
            if listbox.size() <= 0:
                return "break"
            selection = listbox.curselection()
            current_index = selection[0] if selection else 0
            next_index = max(0, min(listbox.size() - 1, current_index + offset))
            listbox.selection_clear(0, tk.END)
            listbox.selection_set(next_index)
            listbox.activate(next_index)
            listbox.see(next_index)
            return "break"

        def on_entry_key_release(event=None) -> None:
            keysym = getattr(event, "keysym", "")
            if keysym in {"Up", "Down", "Return", "Escape", "Tab"}:
                return
            populate()

        entry.bind("<KeyRelease>", on_entry_key_release, add="+")
        entry.bind("<Down>", lambda _event: move_selection(1), add="+")
        entry.bind("<Up>", lambda _event: move_selection(-1), add="+")
        entry.bind("<Return>", choose_selected, add="+")
        listbox.bind("<ButtonRelease-1>", choose_selected, add="+")
        listbox.bind("<Double-Button-1>", choose_selected, add="+")
        listbox.bind("<Return>", choose_selected, add="+")

        populate(preferred=current_value)
        return frame, entry

    def _ensure_editor_macro_tooltip(self) -> None:
        if self.editor_macro_tooltip is not None and self.editor_macro_tooltip.winfo_exists():
            return
        tooltip = self.tk.Toplevel(self.root)
        tooltip.withdraw()
        tooltip.overrideredirect(True)
        tooltip.transient(self.root)
        tooltip.configure(background="#d8c7a3")
        label = self.tk.Label(
            tooltip,
            text="",
            justify=self.tk.LEFT,
            anchor=self.tk.W,
            background="#fff8dd",
            padx=8,
            pady=4,
        )
        label.pack(fill=self.tk.BOTH, expand=True)
        self.editor_macro_tooltip = tooltip
        self.editor_macro_tooltip_label = label

    def _hide_editor_macro_tooltip(self) -> None:
        if self._editor_macro_hover_job is not None:
            try:
                self.root.after_cancel(self._editor_macro_hover_job)
            except Exception:
                pass
        self._editor_macro_hover_job = None
        self._editor_macro_hover_token = None
        self._editor_macro_hover_event = None
        if self.editor_macro_tooltip is not None and self.editor_macro_tooltip.winfo_exists():
            self.editor_macro_tooltip.withdraw()

    def _editor_macro_hover_context(self, event) -> Optional[Tuple[str, str]]:
        if self.current_edit_path is None:
            return None
        try:
            index = self.editor_text.index("@{},{}".format(event.x, event.y))
        except Exception:
            return None
        line_no, column_no = [int(part) for part in index.split(".")]
        line_text = self.editor_text.get("{}.0".format(line_no), "{}.0 lineend".format(line_no))
        for match in re.finditer(r"\$\{[^}\n]+\}|\$\([^\)\n]+\)", line_text):
            if not (match.start() <= column_no < match.end()):
                continue
            token = match.group(0)
            inner = token[2:-1]
            name, has_default, default = inner.partition("=")
            name = name.strip()
            if not name:
                return None
            macro_map = self._editor_known_macro_map()
            value = macro_map.get(name)
            if value is None or value == "":
                value = default.strip() if has_default else "<unset>"
            else:
                value = str(value)
            return token, "{} = {}".format(name, value)
        return None

    def _show_editor_macro_tooltip(self) -> None:
        self._editor_macro_hover_job = None
        if self._editor_macro_hover_event is None:
            return
        context = self._editor_macro_hover_context(self._editor_macro_hover_event)
        if context is None:
            self._hide_editor_macro_tooltip()
            return
        token, text = context
        self._editor_macro_hover_token = token
        self._ensure_editor_macro_tooltip()
        if self.editor_macro_tooltip is None or self.editor_macro_tooltip_label is None:
            return
        self.editor_macro_tooltip_label.configure(text=text)
        x = self.editor_text.winfo_rootx() + self._editor_macro_hover_event.x + 16
        y = self.editor_text.winfo_rooty() + self._editor_macro_hover_event.y + 20
        self.editor_macro_tooltip.geometry("+{}+{}".format(x, y))
        self.editor_macro_tooltip.deiconify()
        self.editor_macro_tooltip.lift()

    def _set_editor_content(self, content: str, line: Optional[int] = None) -> None:
        self._hide_editor_macro_tooltip()
        self._hide_editor_completion()
        self.editor_text.delete("1.0", "end")
        self.editor_text.insert("1.0", content)
        self.editor_text.edit_modified(False)
        self._highlight_editor_line(line)
        self._update_editor_visuals()

    def _update_editor_visuals(self) -> None:
        self._update_editor_gutter()
        self._highlight_current_editor_line()
        self._highlight_matching_bracket()
        self._update_search_highlight()
        self._highlight_editor_syntax()

    def _schedule_editor_update(self) -> None:
        if self._editor_update_job is not None:
            try:
                self.root.after_cancel(self._editor_update_job)
            except Exception:
                pass
        self._editor_update_job = self.root.after(60, self._run_editor_update)

    def _run_editor_update(self) -> None:
        self._editor_update_job = None
        self._update_editor_visuals()
        if self.editor_auto_complete_var.get() or self._editor_completion_forced:
            self._update_editor_completion(self._editor_completion_forced or self._editor_completion_should_open)
        else:
            self._hide_editor_completion()
        self._refresh_resolved_preview()
        self._editor_completion_forced = False
        self._editor_completion_should_open = False

    def _schedule_tree_sync_from_editor(self, delay_ms: int = 120) -> None:
        if self._editor_tree_sync_job is not None:
            try:
                self.root.after_cancel(self._editor_tree_sync_job)
            except Exception:
                pass
        self._editor_tree_sync_job = self.root.after(delay_ms, self._run_tree_sync_from_editor)

    def _cancel_tree_sync_from_editor(self) -> None:
        if self._editor_tree_sync_job is None:
            return
        try:
            self.root.after_cancel(self._editor_tree_sync_job)
        except Exception:
            pass
        self._editor_tree_sync_job = None

    def _run_tree_sync_from_editor(self) -> None:
        self._editor_tree_sync_job = None
        if time.monotonic() < self._editor_mouse_interacting_until:
            self._schedule_tree_sync_from_editor(120)
            return
        self._sync_tree_selection_from_editor()

    def _on_editor_modified(self, _event=None) -> None:
        if not self.editor_text.edit_modified():
            return
        self._hide_editor_macro_tooltip()
        if self.current_edit_path is not None:
            self.file_buffers[self.current_edit_path] = self.editor_text.get("1.0", "end-1c")
        self.editor_text.edit_modified(False)
        self._schedule_editor_update()

    def _on_editor_cursor_changed(self, _event=None) -> None:
        keysym = getattr(_event, "keysym", "")
        char = getattr(_event, "char", "")
        self._hide_editor_macro_tooltip()
        popup_open = bool(
            self.editor_completion_popup is not None
            and self.editor_completion_popup.winfo_viewable()
        )
        should_open = False
        if self.editor_auto_complete_var.get():
            if char == ".":
                should_open = True
            elif popup_open and (char.isalnum() or char == "_" or keysym in {"BackSpace", "Delete"}):
                should_open = True
        self._editor_completion_should_open = should_open
        self._schedule_editor_update()
        navigation_keys = {
            "Up",
            "Down",
            "Left",
            "Right",
            "Home",
            "End",
            "Prior",
            "Next",
            "Return",
            "KP_Enter",
        }
        if keysym in navigation_keys:
            self._schedule_tree_sync_from_editor(180)

    def _on_editor_mouse_press(self, _event=None) -> None:
        self._editor_mouse_interacting_until = time.monotonic() + 0.4
        self._cancel_tree_sync_from_editor()
        self._hide_editor_macro_tooltip()
        self._hide_editor_completion()

    def _on_editor_clicked(self, _event=None) -> None:
        self._editor_mouse_interacting_until = time.monotonic() + 0.35
        self._cancel_tree_sync_from_editor()
        self._editor_completion_should_open = False
        self._schedule_editor_update()

    def _on_editor_mouse_motion(self, event=None) -> None:
        if event is None or not self.editor_macro_hover_var.get():
            return
        context = self._editor_macro_hover_context(event)
        if context is None:
            self._hide_editor_macro_tooltip()
            return
        token, _text = context
        if self._editor_macro_hover_token == token and self.editor_macro_tooltip is not None:
            x = self.editor_text.winfo_rootx() + event.x + 16
            y = self.editor_text.winfo_rooty() + event.y + 20
            self.editor_macro_tooltip.geometry("+{}+{}".format(x, y))
            return
        self._hide_editor_macro_tooltip()
        self._editor_macro_hover_token = token
        self._editor_macro_hover_event = event
        self._editor_macro_hover_job = self.root.after(650, self._show_editor_macro_tooltip)

    def _on_editor_mouse_leave(self, _event=None) -> None:
        self._hide_editor_macro_tooltip()

    def _show_editor_completion_on_demand(self, _event=None) -> str:
        self._editor_completion_forced = True
        self._schedule_editor_update()
        return "break"

    def _update_editor_gutter(self) -> None:
        line_count = int(self.editor_text.index("end-1c").split(".")[0])
        gutter_text = "".join("{}\n".format(line_no) for line_no in range(1, max(1, line_count) + 1))
        self.editor_gutter.configure(state=self.tk.NORMAL)
        self.editor_gutter.delete("1.0", "end")
        self.editor_gutter.insert("1.0", gutter_text)
        self.editor_gutter.configure(state=self.tk.DISABLED)
        self.editor_gutter.yview_moveto(self.editor_text.yview()[0])

    def _highlight_current_editor_line(self) -> None:
        self.editor_text.tag_remove("current_line", "1.0", "end")
        line = self.editor_text.index("insert").split(".")[0]
        self.editor_text.tag_add("current_line", "{}.0".format(line), "{}.0 lineend".format(line))

    def _highlight_matching_bracket(self) -> None:
        self.editor_text.tag_remove("match_bracket", "1.0", "end")
        full_text = self.editor_text.get("1.0", "end-1c")
        if not full_text:
            return

        cursor_offset = len(self.editor_text.get("1.0", "insert"))
        candidate_offsets = []
        if 0 <= cursor_offset - 1 < len(full_text):
            candidate_offsets.append(cursor_offset - 1)
        if 0 <= cursor_offset < len(full_text):
            candidate_offsets.append(cursor_offset)

        pairs = {"(": ")", "[": "]", "{": "}", ")": "(", "]": "[", "}": "{"}
        openings = "([{"
        closings = ")]}"

        for offset in candidate_offsets:
            char = full_text[offset]
            if char not in pairs:
                continue
            if char in openings:
                match_offset = self._find_matching_bracket(full_text, offset, char, pairs[char], forward=True)
            else:
                match_offset = self._find_matching_bracket(full_text, offset, pairs[char], char, forward=False)
            if match_offset is None:
                continue
            start_a = "1.0+{}c".format(offset)
            end_a = "1.0+{}c".format(offset + 1)
            start_b = "1.0+{}c".format(match_offset)
            end_b = "1.0+{}c".format(match_offset + 1)
            self.editor_text.tag_add("match_bracket", start_a, end_a)
            self.editor_text.tag_add("match_bracket", start_b, end_b)
            return

    def _find_matching_bracket(
        self,
        text: str,
        start_offset: int,
        open_char: str,
        close_char: str,
        forward: bool,
    ) -> Optional[int]:
        depth = 0
        if forward:
            for offset in range(start_offset, len(text)):
                char = text[offset]
                if char == open_char:
                    depth += 1
                elif char == close_char:
                    depth -= 1
                    if depth == 0:
                        return offset
            return None
        for offset in range(start_offset, -1, -1):
            char = text[offset]
            if char == close_char:
                depth += 1
            elif char == open_char:
                depth -= 1
                if depth == 0:
                    return offset
        return None

    def _on_search_changed(self, _event=None) -> None:
        if self._search_update_job is not None:
            try:
                self.root.after_cancel(self._search_update_job)
            except Exception:
                pass
        self._search_update_job = self.root.after(60, self._run_search_update)

    def _run_search_update(self) -> None:
        self._search_update_job = None
        self._update_search_highlight()

    def _update_search_highlight(self) -> None:
        self.editor_text.tag_remove("search_match", "1.0", "end")
        self.editor_text.tag_remove("search_current", "1.0", "end")
        query = self._effective_editor_search_query()
        if not query:
            return
        start = "1.0"
        first_match = None
        while True:
            match_start = self.editor_text.search(query, start, stopindex="end", nocase=True)
            if not match_start:
                break
            match_end = "{}+{}c".format(match_start, len(query))
            self.editor_text.tag_add("search_match", match_start, match_end)
            if first_match is None:
                first_match = (match_start, match_end)
            start = match_end
        insert_index = self.editor_text.index("insert")
        current_start = self.editor_text.search(query, insert_index, stopindex="end", nocase=True)
        if not current_start:
            current_start = self.editor_text.search(query, "1.0", stopindex=insert_index, nocase=True)
        if current_start:
            current_end = "{}+{}c".format(current_start, len(query))
            self.editor_text.tag_add("search_current", current_start, current_end)

    def _goto_search_match(self, forward: bool = True) -> None:
        query = self._effective_editor_search_query()
        if not query:
            return
        insert_index = self.editor_text.index("insert")
        if forward:
            match_start = self.editor_text.search(query, "{}+1c".format(insert_index), stopindex="end", nocase=True)
            if not match_start:
                match_start = self.editor_text.search(query, "1.0", stopindex="end", nocase=True)
        else:
            match_start = self.editor_text.search(query, insert_index, stopindex="1.0", backwards=True, nocase=True)
            if not match_start:
                match_start = self.editor_text.search(query, "end-1c", stopindex="1.0", backwards=True, nocase=True)
        if not match_start:
            return
        match_end = "{}+{}c".format(match_start, len(query))
        self.editor_text.mark_set("insert", match_start)
        self.editor_text.tag_remove("sel", "1.0", "end")
        self.editor_text.tag_add("sel", match_start, match_end)
        self.editor_text.see(match_start)
        self._update_search_highlight()

    def _indent_selection(self, _event=None) -> str:
        ranges = self.editor_text.tag_ranges("sel")
        if ranges:
            start_line = int(str(ranges[0]).split(".")[0])
            end_line = int(str(ranges[1]).split(".")[0])
            if str(ranges[1]).endswith(".0") and end_line > start_line:
                end_line -= 1
            for line_no in range(start_line, end_line + 1):
                self.editor_text.insert("{}.0".format(line_no), "    ")
        else:
            self.editor_text.insert("insert", "    ")
        self._schedule_editor_update()
        return "break"

    def _unindent_selection(self, _event=None) -> str:
        ranges = self.editor_text.tag_ranges("sel")
        if ranges:
            start_line = int(str(ranges[0]).split(".")[0])
            end_line = int(str(ranges[1]).split(".")[0])
            if str(ranges[1]).endswith(".0") and end_line > start_line:
                end_line -= 1
        else:
            start_line = end_line = int(self.editor_text.index("insert").split(".")[0])
        for line_no in range(start_line, end_line + 1):
            line_start = "{}.0".format(line_no)
            line_text = self.editor_text.get(line_start, "{}.0 lineend".format(line_no))
            if line_text.startswith("    "):
                self.editor_text.delete(line_start, "{}.4".format(line_no))
            elif line_text.startswith("\t"):
                self.editor_text.delete(line_start, "{}.1".format(line_no))
        self._schedule_editor_update()
        return "break"

    def _on_editor_tab(self, _event=None) -> str:
        if self.editor_completion_popup is not None:
            return self._on_editor_completion_accept()
        return self._indent_selection()

    def _editor_language(self) -> str:
        if self.current_edit_path is None:
            return ""
        suffix = self.current_edit_path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            return "yaml"
        if suffix == ".plc":
            return "plc"
        if suffix in {".cmd", ".script", ".iocsh"}:
            return "startup"
        return ""

    def _highlight_editor_syntax(self) -> None:
        for tag_name in ("syntax_comment", "syntax_string", "syntax_macro", "syntax_keyword", "syntax_number", "syntax_key"):
            self.editor_text.tag_remove(tag_name, "1.0", "end")

        language = self._editor_language()
        if not language:
            return

        text = self.editor_text.get("1.0", "end-1c")
        if not text:
            return

        for match in re.finditer(r"#[^\n]*", text):
            self.editor_text.tag_add("syntax_comment", "1.0+{}c".format(match.start()), "1.0+{}c".format(match.end()))
        for match in re.finditer(r'"[^"\n]*"|\'[^\'\n]*\'', text):
            self.editor_text.tag_add("syntax_string", "1.0+{}c".format(match.start()), "1.0+{}c".format(match.end()))
        for match in re.finditer(r"\$\{[^}\n]+\}|\$\([^\)\n]+\)", text):
            self.editor_text.tag_add("syntax_macro", "1.0+{}c".format(match.start()), "1.0+{}c".format(match.end()))
        for match in re.finditer(r"\b(?:0x[0-9A-Fa-f]+|\d+(?:\.\d+)?)\b", text):
            self.editor_text.tag_add("syntax_number", "1.0+{}c".format(match.start()), "1.0+{}c".format(match.end()))

        if language == "yaml":
            for match in re.finditer(r"(?m)^(\s*[- ]*)?([A-Za-z_][A-Za-z0-9_-]*)(?=\s*:)", text):
                self.editor_text.tag_add(
                    "syntax_key",
                    "1.0+{}c".format(match.start(2)),
                    "1.0+{}c".format(match.end(2)),
                )
            return

        if language == "plc":
            keywords = (
                "VAR",
                "END_VAR",
                "IF",
                "THEN",
                "ELSE",
                "ELSIF",
                "END_IF",
                "FUNCTION",
                "FUNCTION_BLOCK",
                "PROGRAM",
                "TRUE",
                "FALSE",
            )
        else:
            keywords = (
                "epicsEnvSet",
                "epicsEnvUnset",
                "iocshLoad",
                "runScript",
                "require",
                "dbLoadRecords",
                "dbLoadDatabase",
                "dbLoadTemplate",
                "ecmcConfig",
                "ecmcConfigOrDie",
                "ecmcFileExist",
                "system",
                "on",
            )
        keyword_pattern = r"\b(?:{})\b".format("|".join(re.escape(keyword) for keyword in keywords))
        for match in re.finditer(keyword_pattern, text, re.IGNORECASE if language == "plc" else 0):
            self.editor_text.tag_add("syntax_keyword", "1.0+{}c".format(match.start()), "1.0+{}c".format(match.end()))

    def _startup_slave_hw_desc_map(self) -> Dict[int, str]:
        mapping: Dict[int, str] = {}
        if self.latest_startup_tree is None:
            return mapping
        for file_node in self.latest_startup_tree.files:
            for obj in file_node.objects:
                if obj.kind != "slave" or obj.slave_id is None:
                    continue
                hw_desc = dict(obj.details).get("HW_DESC", "").strip()
                if hw_desc:
                    mapping[obj.slave_id] = hw_desc
        return mapping

    def _startup_known_macro_map(self) -> Dict[str, str]:
        macro_map: Dict[str, str] = {}
        if self.latest_startup_tree is None:
            return macro_map

        for file_node in self.latest_startup_tree.files:
            for obj in file_node.objects:
                if obj.kind == "macro":
                    name = obj.title.replace("Macro ", "", 1).strip()
                    summary = obj.summary
                    if "=" in summary:
                        macro_map[name] = summary.split("=", 1)[1].strip()
                    continue
                if obj.kind == "require":
                    for key, value in obj.linked_file_details:
                        macro_map[key] = value
        return macro_map

    def _linked_object_for_current_editor(self) -> Optional[StartupObject]:
        if self.current_edit_path is None or self.latest_startup_tree is None:
            return None
        if self.current_edit_linked_object_key is not None:
            target_key = self.current_edit_linked_object_key
            for file_node in self.latest_startup_tree.files:
                for obj in file_node.objects:
                    if self._object_tree_key(obj) == target_key:
                        return obj
        target = self.current_edit_path.resolve()
        for file_node in self.latest_startup_tree.files:
            for obj in file_node.objects:
                if obj.linked_file is not None and obj.linked_file.resolve() == target:
                    return obj
        return None

    def _editor_known_macro_map(self) -> Dict[str, str]:
        macro_map = self._startup_known_macro_map()
        linked_obj = self._linked_object_for_current_editor()
        if linked_obj is None:
            return macro_map
        for key, value in linked_obj.linked_file_details:
            macro_map[key] = value
        for key, value in linked_obj.command_details:
            if key not in macro_map:
                macro_map[key] = value
        return macro_map

    def _resolve_editor_numeric_token(self, token: str, macro_map: Dict[str, str]) -> Optional[int]:
        cleaned = token.strip()
        if re.fullmatch(r"\d+", cleaned):
            return int(cleaned)
        expanded = _expand_text_macros(cleaned, macro_map).strip()
        if re.fullmatch(r"\d+", expanded):
            return int(expanded)
        return None

    def _resolve_editor_ec_path_base(
        self, text: str, macro_map: Dict[str, str]
    ) -> Optional[Tuple[int, int, str]]:
        cleaned = _strip_wrapper_pairs(_normalize_value(text))
        if not cleaned:
            return None
        expanded = _expand_text_macros(cleaned, macro_map).strip()
        match = re.search(r"\bec(?P<master>\d+)\.s(?P<slave>\d+)\b", expanded)
        if match is None:
            return None
        master_id = _parse_int_value(match.group("master"))
        slave_id = _parse_int_value(match.group("slave"))
        if master_id is None or slave_id is None:
            return None
        return master_id, slave_id, match.group(0)

    def _editor_plc_ec_aliases(self, macro_map: Dict[str, str]) -> Dict[str, Tuple[int, int, str]]:
        if self._editor_language() != "plc":
            return {}
        text = self.editor_text.get("1.0", "end-1c")
        aliases: Dict[str, Tuple[int, int, str]] = {}
        in_var_block = False
        for raw_line in text.splitlines():
            line = _strip_inline_comment(raw_line).strip()
            if not line:
                continue
            upper_line = line.upper()
            if upper_line == "VAR":
                in_var_block = True
                continue
            if upper_line == "END_VAR":
                in_var_block = False
                continue
            if not in_var_block:
                continue
            declaration_match = re.match(
                r"^\s*(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<value>[^;]+?)\s*;?\s*$",
                line,
            )
            if declaration_match is None:
                continue
            resolved = self._resolve_editor_ec_path_base(declaration_match.group("value"), macro_map)
            if resolved is None:
                continue
            aliases[declaration_match.group("name")] = resolved
        return aliases

    def _build_editor_completion_context(
        self,
        master_id: int,
        slave_id: int,
        entry_prefix: str,
        start_index: str,
        end_index: str,
        source_label: str = "",
    ) -> Optional[Dict[str, object]]:
        slave_hw_desc = self._startup_slave_hw_desc_map().get(slave_id, "")
        if not slave_hw_desc:
            return None

        available_entries = sorted(self.inventory.hardware_entries.get(slave_hw_desc, set()))
        if not available_entries:
            return None

        matches = [entry for entry in available_entries if entry.lower().startswith(entry_prefix.lower())]
        if not matches:
            return None

        return {
            "master_id": master_id,
            "slave_id": slave_id,
            "hw_desc": slave_hw_desc,
            "entry_prefix": entry_prefix,
            "matches": matches,
            "start_index": start_index,
            "end_index": end_index,
            "source_label": source_label,
        }

    def _current_editor_completion_context(self) -> Optional[Dict[str, object]]:
        if self._editor_language() not in {"yaml", "plc"} or self.current_edit_path is None:
            return None

        insert_index = self.editor_text.index("insert")
        line_no = int(insert_index.split(".")[0])
        line_to_cursor = self.editor_text.get("{}.0".format(line_no), insert_index)
        macro_map = self._editor_known_macro_map()
        token_pattern = r"(?:\d+|\$\{[A-Za-z0-9_]+(?:=[^}]*)?\}|\$\([A-Za-z0-9_]+(?:=[^\)]*)?\))"
        match = re.search(
            r"ec(?P<master>{token})\.s(?P<slave>{token})\.(?P<entry>[A-Za-z_][A-Za-z0-9_]*)?$".format(token=token_pattern),
            line_to_cursor,
        )
        if match is not None:
            master_id = self._resolve_editor_numeric_token(match.group("master"), macro_map)
            slave_id = self._resolve_editor_numeric_token(match.group("slave"), macro_map)
            if master_id is None or slave_id is None:
                return None
            entry_prefix = match.group("entry") or ""
            start_col = len(line_to_cursor) - len(entry_prefix)
            start_index = "{}.{}".format(line_no, start_col)
            return self._build_editor_completion_context(master_id, slave_id, entry_prefix, start_index, insert_index)

        if self._editor_language() == "plc":
            alias_match = re.search(r"(?P<alias>[A-Za-z_][A-Za-z0-9_]*)\.(?P<entry>[A-Za-z_][A-Za-z0-9_]*)?$", line_to_cursor)
            if alias_match is None:
                return None
            alias_name = alias_match.group("alias")
            alias_info = self._editor_plc_ec_aliases(macro_map).get(alias_name)
            if alias_info is None:
                return None
            master_id, slave_id, resolved_path = alias_info
            entry_prefix = alias_match.group("entry") or ""
            start_col = len(line_to_cursor) - len(entry_prefix)
            start_index = "{}.{}".format(line_no, start_col)
            return self._build_editor_completion_context(
                master_id,
                slave_id,
                entry_prefix,
                start_index,
                insert_index,
                source_label="{} -> {}".format(alias_name, resolved_path),
            )
        return None

    def _ensure_editor_completion_popup(self) -> None:
        if self.editor_completion_popup is not None and self.editor_completion_popup.winfo_exists():
            return

        popup = self.tk.Toplevel(self.root)
        popup.withdraw()
        popup.overrideredirect(True)
        popup.transient(self.root)
        popup.configure(background="#d8c7a3")

        frame = self.ttk.Frame(popup, padding=1)
        frame.pack(fill=self.tk.BOTH, expand=True)

        label = self.ttk.Label(frame, textvariable=self.editor_completion_label_var, anchor=self.tk.W)
        label.pack(fill=self.tk.X, padx=4, pady=(4, 2))

        listbox = self.tk.Listbox(
            frame,
            width=44,
            height=8,
            exportselection=False,
            activestyle="none",
        )
        listbox.pack(fill=self.tk.BOTH, expand=True, padx=4, pady=(0, 4))
        listbox.bind("<ButtonRelease-1>", self._accept_editor_completion_from_listbox)

        self.editor_completion_popup = popup
        self.editor_completion_listbox = listbox

    def _show_editor_completion(self, context: Dict[str, object]) -> None:
        self._ensure_editor_completion_popup()
        if self.editor_completion_popup is None or self.editor_completion_listbox is None:
            return

        matches = list(context["matches"])
        previous_value = None
        if self.editor_completion_popup.winfo_viewable():
            selection = self.editor_completion_listbox.curselection()
            if selection:
                previous_value = self.editor_completion_listbox.get(selection[0])
        self.editor_completion_candidates = matches
        self.editor_completion_range = (str(context["start_index"]), str(context["end_index"]))
        label = "ec{}.s{} | {}".format(context["master_id"], context["slave_id"], context["hw_desc"])
        source_label = str(context.get("source_label", "") or "").strip()
        if source_label:
            label = "{} | {}".format(source_label, label)
        self.editor_completion_label_var.set(label)

        self.editor_completion_listbox.delete(0, self.tk.END)
        for item in matches:
            self.editor_completion_listbox.insert(self.tk.END, item)
        self.editor_completion_listbox.configure(height=min(8, max(1, len(matches))))
        if matches:
            selected_index = 0
            if previous_value in matches:
                selected_index = matches.index(previous_value)
            self.editor_completion_listbox.selection_clear(0, self.tk.END)
            self.editor_completion_listbox.selection_set(selected_index)
            self.editor_completion_listbox.activate(selected_index)
            self.editor_completion_listbox.see(selected_index)

        bbox = self.editor_text.bbox("insert")
        if bbox is None:
            self._hide_editor_completion()
            return

        x = self.editor_text.winfo_rootx() + bbox[0]
        y = self.editor_text.winfo_rooty() + bbox[1] + bbox[3] + 2
        self.editor_completion_popup.geometry("+{}+{}".format(x, y))
        self.editor_completion_popup.deiconify()
        self.editor_completion_popup.lift()

    def _hide_editor_completion(self) -> None:
        self.editor_completion_candidates = []
        self.editor_completion_range = None
        if self.editor_completion_popup is not None and self.editor_completion_popup.winfo_exists():
            self.editor_completion_popup.withdraw()

    def _update_editor_completion(self, force: bool = False) -> None:
        context = self._current_editor_completion_context()
        if context is None:
            self._hide_editor_completion()
            return
        if force or self.editor_completion_popup is not None and self.editor_completion_popup.winfo_viewable():
            self._show_editor_completion(context)
            return
        self._hide_editor_completion()

    def _move_editor_completion_selection(self, delta: int) -> None:
        if self.editor_completion_listbox is None or not self.editor_completion_candidates:
            return
        selection = self.editor_completion_listbox.curselection()
        current_index = selection[0] if selection else 0
        next_index = max(0, min(len(self.editor_completion_candidates) - 1, current_index + delta))
        self.editor_completion_listbox.selection_clear(0, self.tk.END)
        self.editor_completion_listbox.selection_set(next_index)
        self.editor_completion_listbox.activate(next_index)
        self.editor_completion_listbox.see(next_index)

    def _on_editor_completion_down(self, _event=None) -> Optional[str]:
        if self.editor_completion_popup is None or not self.editor_completion_popup.winfo_viewable():
            return None
        self._move_editor_completion_selection(1)
        return "break"

    def _on_editor_completion_up(self, _event=None) -> Optional[str]:
        if self.editor_completion_popup is None or not self.editor_completion_popup.winfo_viewable():
            return None
        self._move_editor_completion_selection(-1)
        return "break"

    def _insert_editor_completion(self, value: str) -> None:
        if self.editor_completion_range is None:
            return
        start_index, end_index = self.editor_completion_range
        self.editor_text.delete(start_index, end_index)
        self.editor_text.insert(start_index, value)
        self.editor_text.mark_set("insert", "{}+{}c".format(start_index, len(value)))
        if self.current_edit_path is not None:
            self.file_buffers[self.current_edit_path] = self.editor_text.get("1.0", "end-1c")
        self._hide_editor_completion()
        self._schedule_editor_update()

    def _on_editor_completion_accept(self, _event=None) -> Optional[str]:
        if self.editor_completion_popup is None or not self.editor_completion_popup.winfo_viewable():
            return None
        if self.editor_completion_listbox is None:
            return "break"
        selection = self.editor_completion_listbox.curselection()
        if not selection:
            if not self.editor_completion_candidates:
                self._hide_editor_completion()
                return "break"
            selection = (0,)
        self._insert_editor_completion(self.editor_completion_candidates[selection[0]])
        return "break"

    def _accept_editor_completion_from_listbox(self, _event=None) -> str:
        self._on_editor_completion_accept()
        self.editor_text.focus_set()
        return "break"

    def _on_editor_completion_escape(self, _event=None) -> Optional[str]:
        if self.editor_completion_popup is None or not self.editor_completion_popup.winfo_viewable():
            return None
        self._hide_editor_completion()
        return "break"

    def _set_editor_tree_highlight(self, item_id: str) -> None:
        if self._editor_tree_highlight_item == item_id:
            try:
                self.startup_tree.see(item_id)
            except Exception:
                self._editor_tree_highlight_item = None
            return
        if self._editor_tree_highlight_item:
            try:
                previous_tags = list(self.startup_tree.item(self._editor_tree_highlight_item, "tags") or ())
                if "editor-current" in previous_tags:
                    previous_tags.remove("editor-current")
                    self.startup_tree.item(self._editor_tree_highlight_item, tags=tuple(previous_tags))
            except Exception:
                pass
        current_tags = list(self.startup_tree.item(item_id, "tags") or ())
        if "editor-current" not in current_tags:
            current_tags.append("editor-current")
            self.startup_tree.item(item_id, tags=tuple(current_tags))
        self._editor_tree_highlight_item = item_id
        self.startup_tree.see(item_id)

    def _populate_param_tree_for_entry(self, entry_type: str, payload) -> None:
        self._update_selection_badges((entry_type, payload))
        self.selection_header_var.set(self._selection_header_text((entry_type, payload)))
        if entry_type == "file":
            file_node = payload
            rows = [
                ("PATH", self._relative_display(file_node.path)),
                ("SOURCE_LINE", str(file_node.parent_line)),
                ("OBJECTS", str(len(file_node.objects))),
            ]
            if file_node.parent_path is not None:
                rows.insert(1, ("PARENT_FILE", self._relative_display(file_node.parent_path)))
            self._populate_param_tree(rows)
            self._refresh_quick_edit_panel((entry_type, payload))
            return
        if entry_type == "category-group":
            file_path, category, count = payload
            self._populate_param_tree(
                [
                    ("TYPE", "group"),
                    ("CATEGORY", category),
                    ("FILE", self._relative_display(file_path)),
                    ("OBJECTS", str(count)),
                ]
            )
            self._refresh_quick_edit_panel(None)
            return

        obj = payload
        rows = [
            ("TYPE", obj.kind),
            ("TITLE", obj.title),
            ("SOURCE", "{}:{}".format(self._relative_display(obj.source), obj.line)),
        ]
        seen_keys = set(key for key, _value in rows)
        if obj.linked_file is not None:
            rows.append(("FILE", self._relative_display(obj.linked_file)))
            seen_keys.add("FILE")
        for key, value in obj.details:
            if key in seen_keys:
                continue
            rows.append((key, value))
            seen_keys.add(key)
        self._populate_param_tree(rows)
        self._refresh_quick_edit_panel((entry_type, payload))

    def _sync_tree_selection_from_editor(self) -> None:
        if self.current_edit_path is None:
            return
        current_path = self.current_edit_path.resolve()
        line = int(self.editor_text.index("insert").split(".")[0])
        location = (current_path, line)
        if self._last_editor_sync_location == location:
            return
        self._last_editor_sync_location = location

        object_key = None
        for candidate_key in self.object_tree_items:
            source_path, source_line, _kind, _title = candidate_key
            if source_path == current_path and source_line == line:
                object_key = candidate_key
                break
        if object_key is not None:
            item_id = self.object_tree_items[object_key]
            self._set_editor_tree_highlight(item_id)
            entry = self.startup_item_map.get(item_id)
            if entry is not None:
                self._populate_param_tree_for_entry(*entry)
                self._refresh_context_panel(entry)
            return

        if self.current_edit_linked_object_key is not None:
            linked_item = self.linked_file_item_by_object_key.get(self.current_edit_linked_object_key)
            if linked_item is not None:
                self._set_editor_tree_highlight(linked_item)
                entry = self.startup_item_map.get(linked_item)
                if entry is not None:
                    self._populate_param_tree_for_entry(*entry)
                    self._refresh_context_panel(entry)
                return

        linked_items = self.linked_file_tree_items.get(current_path, [])
        if len(linked_items) == 1:
            item_id = linked_items[0]
            self._set_editor_tree_highlight(item_id)
            entry = self.startup_item_map.get(item_id)
            if entry is not None:
                self._populate_param_tree_for_entry(*entry)
                self._refresh_context_panel(entry)
            return

        file_item = self.file_tree_items.get(current_path)
        if file_item is not None:
            self._set_editor_tree_highlight(file_item)
            entry = self.startup_item_map.get(file_item)
            if entry is not None:
                self._populate_param_tree_for_entry(*entry)
                self._refresh_context_panel(entry)

    def _new_startup(self) -> bool:
        from tkinter import filedialog, messagebox

        picked = filedialog.asksaveasfilename(
            parent=self.root,
            title="Create ecmc startup file",
            initialfile="startup.cmd",
            defaultextension=".cmd",
            filetypes=[("Startup files", "*.cmd *.script *.iocsh"), ("All files", "*")],
        )
        if not picked:
            return False
        path = Path(picked).expanduser().resolve()
        try:
            # New Startup must never overwrite an existing project.
            with path.open("x", encoding="utf-8") as startup:
                startup.write("# ecmc startup configuration\n")
        except FileExistsError:
            messagebox.showerror("File already exists", "Choose a new filename, or use Open for this file.", parent=self.root)
            return False
        except OSError as exc:
            messagebox.showerror("Cannot create startup file", str(exc), parent=self.root)
            return False
        self._open_startup(path, validate_now=False)
        self.status_var.set("Created {}. Use Add > Require, then Add > Slave to begin.".format(path.name))
        return True

    def _browse_startup(self) -> None:
        from tkinter import filedialog

        current = self.startup_var.get().strip() or "."
        picked = filedialog.askopenfilename(
            title="Select ecmc startup file",
            initialdir=str(Path(current).expanduser().parent if current else Path.cwd()),
            filetypes=[
                ("Startup files", "*.cmd *.script *.iocsh"),
                ("All files", "*"),
            ],
        )
        if picked:
            self.startup_var.set(picked)
            self._load_startup_from_entry()

    def _load_startup_from_entry(self) -> None:
        from tkinter import messagebox

        value = self.startup_var.get().strip()
        if not value:
            messagebox.showerror("Missing startup file", "Select a startup file first.")
            return

        path = Path(value).expanduser()
        if not path.is_absolute():
            path = path.resolve()
        self._open_startup(path, validate_now=False)

    def _open_startup(self, path: Path, validate_now: bool) -> None:
        from tkinter import messagebox

        if not path.exists():
            messagebox.showerror("Startup file missing", f"File not found:\n{path}")
            return

        self.startup_var.set(str(path))
        self._open_file_in_editor(path)
        self._refresh_startup_tree()
        if validate_now:
            self._validate_current_project()

    def _remember_current_buffer(self) -> None:
        if self.current_edit_path is None:
            return
        self.file_buffers[self.current_edit_path] = self.editor_text.get("1.0", "end-1c")

    def _open_file_in_editor(
        self,
        path: Path,
        line: Optional[int] = None,
        linked_object_key: Optional[Tuple[Path, int, str, str]] = None,
    ) -> None:
        from tkinter import messagebox

        resolved = path.resolve()
        self._remember_current_buffer()

        if resolved in self.file_buffers:
            content = self.file_buffers[resolved]
        elif resolved.exists():
            content = _read_text(resolved)
            self.file_buffers[resolved] = content
        else:
            messagebox.showerror("File missing", f"Cannot open missing file:\n{resolved}")
            return

        self.current_edit_path = resolved
        self._last_editor_sync_location = None
        self.current_edit_linked_object_key = linked_object_key
        self.editor_file_var.set(str(resolved))
        self._set_editor_content(content, line=line)
        self._highlight_tree_target_line(line)
        self._sync_file_browser_selection(resolved)
        self._refresh_context_panel()
        self._refresh_resolved_preview()
        self.status_var.set(f"Opened {resolved.name}")

    def _highlight_editor_line(self, line: Optional[int]) -> None:
        if line is None or line <= 0:
            return
        start = f"{line}.0"
        self.editor_text.mark_set("insert", start)
        self.editor_text.see(start)
        self._highlight_current_editor_line()

    def _highlight_tree_target_line(self, line: Optional[int]) -> None:
        self.editor_text.tag_remove("tree_target_line", "1.0", "end")
        self.editor_gutter.tag_remove("tree_target_line", "1.0", "end")
        if self._editor_target_line_clear_job is not None:
            try:
                self.root.after_cancel(self._editor_target_line_clear_job)
            except Exception:
                pass
        self._editor_target_line_clear_job = None
        if line is None or line <= 0:
            return
        start = f"{line}.0"
        end = f"{line}.0 lineend +1c"
        self.editor_text.tag_add("tree_target_line", start, end)
        self.editor_gutter.tag_add("tree_target_line", start, end)
        self.editor_text.tag_raise("tree_target_line")
        self.editor_gutter.tag_raise("tree_target_line")
        self._editor_target_line_clear_job = self.root.after(
            2400,
            lambda: (
                self.editor_text.tag_remove("tree_target_line", "1.0", "end"),
                self.editor_gutter.tag_remove("tree_target_line", "1.0", "end"),
            ),
        )

    def _save_current_file(self) -> None:
        from tkinter import messagebox

        if self.current_edit_path is None:
            messagebox.showerror("No file open", "There is no file loaded in the editor.")
            return

        self._remember_current_buffer()
        saved_count = self._save_buffered_paths([self.current_edit_path])
        if saved_count:
            self.status_var.set(f"Saved {self.current_edit_path.name}")
            self._refresh_startup_tree()
        else:
            self.status_var.set(f"No changes in {self.current_edit_path.name}")

    def _on_ctrl_s(self, _event=None) -> str:
        self._save_current_file()
        return "break"

    def _save_buffered_paths(self, paths: List[Path]) -> int:
        saved_count = 0
        for path in paths:
            resolved = path.resolve()
            if resolved not in self.file_buffers:
                continue
            content = self.file_buffers[resolved]
            current_disk = _read_text(resolved) if resolved.exists() else None
            if current_disk == content:
                continue
            resolved.write_text(content, encoding="utf-8")
            saved_count += 1
        return saved_count

    def _save_all_files(self) -> None:
        self._remember_current_buffer()
        paths = sorted(self.file_buffers.keys(), key=lambda path: str(path))
        saved_count = self._save_buffered_paths(paths)
        if saved_count == 0:
            self.status_var.set("No buffered file changes to save")
        elif saved_count == 1:
            self.status_var.set("Saved 1 buffered file")
        else:
            self.status_var.set("Saved {} buffered files".format(saved_count))
        if saved_count:
            self._refresh_startup_tree()

    def _reload_current_from_disk(self) -> None:
        from tkinter import messagebox

        if self.current_edit_path is None:
            messagebox.showerror("No file open", "There is no file loaded in the editor.")
            return
        if not self.current_edit_path.exists():
            messagebox.showerror("File missing", f"File not found:\n{self.current_edit_path}")
            return

        content = _read_text(self.current_edit_path)
        self.file_buffers[self.current_edit_path] = content
        self._set_editor_content(content)
        self._refresh_resolved_preview()
        self.status_var.set(f"Reloaded {self.current_edit_path.name}")

    def _refresh_startup_tree(self) -> None:
        from tkinter import messagebox

        startup_value = self.startup_var.get().strip()
        if not startup_value:
            return

        startup_path = Path(startup_value).expanduser()
        if not startup_path.is_absolute():
            startup_path = startup_path.resolve()
        if not startup_path.exists():
            messagebox.showerror("Startup file missing", f"File not found:\n{startup_path}")
            return

        self._remember_current_buffer()
        if startup_path not in self.file_buffers:
            self.file_buffers[startup_path] = _read_text(startup_path)
        startup_text = self.file_buffers[startup_path]
        tree_state = self._capture_startup_tree_state()

        self.latest_startup_tree = build_startup_tree(
            startup_path=startup_path,
            startup_text=startup_text,
            inventory=self.inventory,
            buffer_lookup=self.file_buffers,
        )
        self._populate_startup_tree(startup_path, self.latest_startup_tree, tree_state=tree_state)
        self._populate_file_browser(startup_path)
        self._refresh_context_panel()
        self._refresh_resolved_preview()
        self.status_var.set(f"Loaded {startup_path.name}")

    def _validate_current_project(self) -> None:
        from tkinter import messagebox

        startup_value = self.startup_var.get().strip()
        if not startup_value:
            messagebox.showerror("Missing startup file", "Select a startup file first.")
            return

        startup_path = Path(startup_value).expanduser()
        if not startup_path.is_absolute():
            startup_path = startup_path.resolve()
        if not startup_path.exists():
            messagebox.showerror("Startup file missing", f"File not found:\n{startup_path}")
            return

        self._remember_current_buffer()
        if startup_path not in self.file_buffers:
            self.file_buffers[startup_path] = _read_text(startup_path)
        startup_text = self.file_buffers[startup_path]

        result = validate_project(
            startup_path=startup_path,
            startup_text=startup_text,
            inventory=self.inventory,
            buffer_lookup=self.file_buffers,
        )
        self.latest_result = result
        self._refresh_startup_tree()

        error_count = sum(1 for issue in result.issues if issue.severity == "error")
        warning_count = sum(1 for issue in result.issues if issue.severity == "warning")
        self.status_var.set(
            f"Validated {startup_path.name}: {error_count} error(s), {warning_count} warning(s), "
            f"{len(result.references)} reference(s)"
        )
        self._show_validation_results(startup_path, result)

    def _tree_entry_restore_key(self, item_id: str) -> Optional[Tuple[object, ...]]:
        entry = self.startup_item_map.get(item_id)
        if entry is None:
            return None
        entry_type, payload = entry
        if entry_type == "file":
            return ("file", payload.path.resolve())
        if entry_type == "category-group":
            file_path, category, _count = payload
            return ("category-group", file_path.resolve(), category)
        if not isinstance(payload, StartupObject):
            return None
        object_key = self._object_tree_key(payload)
        if entry_type == "object":
            return ("object", object_key)
        if entry_type in {"detail", "linked-detail"}:
            return (entry_type, object_key, self._tree_text_logical_name(self.startup_tree.item(item_id, "text")))
        if entry_type in {"detail-group", "linked-detail-group", "linked-file"}:
            return (entry_type, object_key)
        return None

    def _capture_startup_tree_state(self) -> Dict[str, object]:
        expanded: Set[Tuple[object, ...]] = set()
        for item_id in self.startup_tree.get_children(""):
            stack = [item_id]
            while stack:
                current = stack.pop()
                if self.startup_tree.item(current, "open"):
                    restore_key = self._tree_entry_restore_key(current)
                    if restore_key is not None:
                        expanded.add(restore_key)
                stack.extend(self.startup_tree.get_children(current))
        selected_key = None
        selected = self.startup_tree.selection()
        if selected:
            selected_key = self._tree_entry_restore_key(selected[0])
        return {"expanded": expanded, "selected": selected_key}

    def _find_tree_item_by_restore_key(self, restore_key: Optional[Tuple[object, ...]]) -> Optional[str]:
        if restore_key is None:
            return None
        for item_id in self.startup_item_map:
            if self._tree_entry_restore_key(item_id) == restore_key:
                return item_id
        return None

    def _populate_startup_tree(
        self,
        startup_path: Path,
        startup_tree: StartupTreeModel,
        tree_state: Optional[Dict[str, object]] = None,
    ) -> None:
        self.startup_item_map.clear()
        self.object_tree_items.clear()
        self.linked_file_tree_items.clear()
        self.linked_file_item_by_object_key.clear()
        self.file_tree_items.clear()
        self._editor_tree_highlight_item = None
        self.startup_tree.delete(*self.startup_tree.get_children(""))
        self.param_tree.delete(*self.param_tree.get_children(""))
        expanded_keys = set(tree_state.get("expanded", set())) if tree_state else set()
        selected_key = tree_state.get("selected") if tree_state else None
        issue_severity_by_path: Dict[Path, str] = {}
        issue_severity_by_object_key: Dict[Tuple[Path, int, str, str], str] = {}
        dirty_state_by_path: Dict[Path, bool] = {}
        filter_kind = self._tree_filter_kind()
        tree_view_mode = self._tree_view_mode()
        tree_sort_mode = self._tree_sort_mode()
        search_query = self._tree_search_query()
        compact_view = bool(self.tree_compact_var.get())
        filtered_view = compact_view or filter_kind != "all" or bool(search_query)
        total_objects = 0
        total_slaves = 0
        total_axes = 0
        total_plcs = 0
        visible_objects = 0
        total_errors = 0
        total_warnings = 0
        total_dirty = 0
        total_missing = 0

        if self.latest_result is not None:
            for issue in self.latest_result.issues:
                if issue.severity not in {"error", "warning"}:
                    continue
                source_path = issue.source.resolve()
                issue_severity_by_path[source_path] = self._worst_status(
                    issue_severity_by_path.get(source_path, ""),
                    issue.severity,
                )
                for file_node in startup_tree.files:
                    for obj in file_node.objects:
                        object_key = self._object_tree_key(obj)
                        if source_path == obj.source.resolve() and issue.line == obj.line:
                            issue_severity_by_object_key[object_key] = self._worst_status(
                                issue_severity_by_object_key.get(object_key, ""),
                                issue.severity,
                            )
                        elif obj.linked_file is not None and source_path == obj.linked_file.resolve():
                            issue_severity_by_object_key[object_key] = self._worst_status(
                                issue_severity_by_object_key.get(object_key, ""),
                                issue.severity,
                            )

        def path_is_dirty(path: Optional[Path]) -> bool:
            if path is None:
                return False
            resolved = path.resolve()
            if resolved in dirty_state_by_path:
                return dirty_state_by_path[resolved]
            if resolved not in self.file_buffers:
                dirty_state_by_path[resolved] = False
                return False
            buffered = self.file_buffers[resolved]
            if not resolved.exists():
                dirty_state_by_path[resolved] = bool(buffered)
                return dirty_state_by_path[resolved]
            dirty_state_by_path[resolved] = _read_text(resolved) != buffered
            return dirty_state_by_path[resolved]

        file_items: Dict[Path, str] = {}
        for file_node in startup_tree.files:
            total_objects += len(file_node.objects)
            total_slaves += sum(1 for obj in file_node.objects if obj.kind == "slave")
            total_axes += sum(1 for obj in file_node.objects if obj.kind == "axis")
            total_plcs += sum(1 for obj in file_node.objects if obj.kind == "plc")
            parent_item = ""
            if file_node.parent_path is not None:
                parent_item = file_items.get(file_node.parent_path, "")
            file_path = file_node.path.resolve()
            file_severity = issue_severity_by_path.get(file_path, "")
            file_dirty = path_is_dirty(file_path)
            if file_severity == "error":
                total_errors += 1
            elif file_severity == "warning":
                total_warnings += 1
            if file_dirty:
                total_dirty += 1
            parent_key_by_key: Dict[Tuple[Path, int, str, str], Optional[Tuple[Path, int, str, str]]] = {}
            visible_object_keys: Set[Tuple[Path, int, str, str]] = set()
            slave_keys: Dict[int, Tuple[Path, int, str, str]] = {}
            axis_keys: Dict[int, Tuple[Path, int, str, str]] = {}
            plc_keys: Dict[int, Tuple[Path, int, str, str]] = {}
            last_plc_key: Optional[Tuple[Path, int, str, str]] = None

            for obj in file_node.objects:
                object_key = self._object_tree_key(obj)
                parent_key = None
                if obj.kind in {"component", "ecsdo", "ecdataitem", "slave_config"} and obj.parent_slave_id is not None:
                    parent_key = slave_keys.get(obj.parent_slave_id)
                elif obj.kind == "encoder" and obj.parent_axis_line is not None:
                    parent_key = axis_keys.get(obj.parent_axis_line)
                elif obj.kind in {"plcvar_analog", "plcvar_binary"}:
                    if obj.parent_plc_id is not None:
                        parent_key = plc_keys.get(obj.parent_plc_id, last_plc_key)
                    else:
                        parent_key = last_plc_key
                parent_key_by_key[object_key] = parent_key

                object_severity = issue_severity_by_object_key.get(object_key, "")
                source_dirty = path_is_dirty(obj.source)
                linked_dirty = path_is_dirty(obj.linked_file) if obj.linked_file is not None else False
                linked_missing = bool(obj.linked_file is not None and not obj.linked_file.exists())
                if object_severity == "error":
                    total_errors += 1
                elif object_severity == "warning":
                    total_warnings += 1
                if source_dirty or linked_dirty:
                    total_dirty += 1
                if linked_missing:
                    total_missing += 1
                if self._object_matches_tree_view(
                    obj,
                    filter_kind,
                    search_query,
                    object_severity,
                    source_dirty,
                    linked_dirty,
                    linked_missing,
                ):
                    visible_object_keys.add(object_key)

                if obj.kind == "slave" and obj.slave_id is not None:
                    slave_keys[obj.slave_id] = object_key
                if obj.kind == "axis":
                    axis_keys[obj.line] = object_key
                if obj.kind == "plc":
                    last_plc_key = object_key
                    if obj.parent_plc_id is not None:
                        plc_keys[obj.parent_plc_id] = object_key
                    else:
                        for key, value in obj.details:
                            if key == "PLC_ID":
                                parsed_plc_id = _parse_int_value(value)
                                if parsed_plc_id is not None:
                                    plc_keys[parsed_plc_id] = object_key
                                break

            for object_key in list(visible_object_keys):
                parent_key = parent_key_by_key.get(object_key)
                while parent_key is not None and parent_key not in visible_object_keys:
                    visible_object_keys.add(parent_key)
                    parent_key = parent_key_by_key.get(parent_key)

            file_badge = self._tree_status_badge(severity=file_severity, dirty=file_dirty)
            file_tags = ("node-file",) + self._tree_status_tags(severity=file_severity, dirty=file_dirty)
            visible_file_objects = sum(1 for obj in file_node.objects if self._object_tree_key(obj) in visible_object_keys)
            visible_objects += visible_file_objects
            file_summary = "{} object(s)".format(len(file_node.objects))
            if filtered_view:
                file_summary = "{} / {} shown".format(visible_file_objects, len(file_node.objects))
            file_item = self.startup_tree.insert(
                parent_item,
                "end",
                text=file_badge + self._prefixed_tree_text("▣", self._relative_display(file_node.path)),
                values=(file_summary,),
                open=filtered_view
                or ("file", file_node.path.resolve()) in expanded_keys
                or file_node.path.resolve() == startup_path.resolve(),
                tags=file_tags,
            )
            file_items[file_node.path] = file_item
            self.file_tree_items[file_node.path.resolve()] = file_item
            self.startup_item_map[file_item] = ("file", file_node)
            category_items: Dict[str, str] = {}
            if tree_view_mode == "objects":
                category_counts: Dict[str, int] = {}
                category_errors: Dict[str, int] = {}
                category_warnings: Dict[str, int] = {}
                category_dirty: Dict[str, int] = {}
                category_missing: Dict[str, int] = {}
                for obj in file_node.objects:
                    object_key = self._object_tree_key(obj)
                    if object_key not in visible_object_keys or parent_key_by_key.get(object_key) is not None:
                        continue
                    category = self._tree_category_for_object(obj)
                    category_counts[category] = category_counts.get(category, 0) + 1
                    object_severity = issue_severity_by_object_key.get(object_key, "")
                    if object_severity == "error":
                        category_errors[category] = category_errors.get(category, 0) + 1
                    elif object_severity == "warning":
                        category_warnings[category] = category_warnings.get(category, 0) + 1
                    object_dirty = path_is_dirty(obj.source) or (
                        obj.linked_file is not None and path_is_dirty(obj.linked_file)
                    )
                    if object_dirty:
                        category_dirty[category] = category_dirty.get(category, 0) + 1
                    if obj.linked_file is not None and not obj.linked_file.exists():
                        category_missing[category] = category_missing.get(category, 0) + 1
                for category in ("Slaves", "Axes", "PLCs", "Macros", "ECMC", "Other"):
                    count = category_counts.get(category, 0)
                    if count <= 0:
                        continue
                    category_error_count = category_errors.get(category, 0)
                    category_warning_count = category_warnings.get(category, 0)
                    category_dirty_count = category_dirty.get(category, 0)
                    category_missing_count = category_missing.get(category, 0)
                    category_badge = self._tree_status_badge(
                        severity="error" if category_error_count else ("warning" if category_warning_count else ""),
                        dirty=category_dirty_count > 0,
                        missing=category_missing_count > 0,
                    )
                    category_tags = ("node-category",) + self._tree_status_tags(
                        severity="error" if category_error_count else ("warning" if category_warning_count else ""),
                        dirty=category_dirty_count > 0,
                        missing=category_missing_count > 0,
                    )
                    category_item = self.startup_tree.insert(
                        file_item,
                        "end",
                        text=category_badge + self._prefixed_tree_text("▸", category),
                        values=(
                            self._tree_category_summary_text(
                                count,
                                category_error_count,
                                category_warning_count,
                                category_dirty_count,
                                category_missing_count,
                            ),
                        ),
                        open=filtered_view
                        or ("category-group", file_node.path.resolve(), category) in expanded_keys,
                        tags=category_tags,
                    )
                    category_items[category] = category_item
                    self.startup_item_map[category_item] = ("category-group", (file_node.path.resolve(), category, count))
            slave_items: Dict[int, str] = {}
            axis_items: Dict[int, str] = {}
            plc_items: Dict[int, str] = {}
            last_plc_item = ""
            top_level_flow_index = 0
            ordered_objects = list(file_node.objects)
            if tree_view_mode == "objects":
                object_by_key = {self._object_tree_key(obj): obj for obj in file_node.objects}

                def top_level_key_for(object_key: Tuple[Path, int, str, str]) -> Tuple[Path, int, str, str]:
                    current_key = object_key
                    parent_key = parent_key_by_key.get(current_key)
                    while parent_key is not None:
                        current_key = parent_key
                        parent_key = parent_key_by_key.get(current_key)
                    return current_key

                top_level_keys = [
                    self._object_tree_key(obj)
                    for obj in file_node.objects
                    if self._object_tree_key(obj) in visible_object_keys and parent_key_by_key.get(self._object_tree_key(obj)) is None
                ]
                sorted_top_level_keys = sorted(
                    top_level_keys,
                    key=lambda key: self._tree_sort_value_for_object(object_by_key[key], tree_sort_mode),
                )
                top_level_rank = {key: index for index, key in enumerate(sorted_top_level_keys)}
                ordered_objects = sorted(
                    file_node.objects,
                    key=lambda obj: (
                        top_level_rank.get(top_level_key_for(self._object_tree_key(obj)), len(sorted_top_level_keys)),
                        self._object_tree_key(obj)[1],
                    ),
                )

            for obj in ordered_objects:
                object_key = self._object_tree_key(obj)
                if object_key not in visible_object_keys:
                    continue
                obj_parent_item = file_item
                if obj.kind in {"component", "ecsdo", "ecdataitem", "slave_config"} and obj.parent_slave_id is not None:
                    obj_parent_item = slave_items.get(obj.parent_slave_id, file_item)
                elif obj.kind == "encoder" and obj.parent_axis_line is not None:
                    obj_parent_item = axis_items.get(obj.parent_axis_line, file_item)
                elif obj.kind in {"plcvar_analog", "plcvar_binary"}:
                    if obj.parent_plc_id is not None:
                        obj_parent_item = plc_items.get(obj.parent_plc_id, last_plc_item or file_item)
                    elif last_plc_item:
                        obj_parent_item = last_plc_item
                if obj_parent_item == file_item and tree_view_mode == "objects":
                    obj_parent_item = category_items.get(self._tree_category_for_object(obj), file_item)
                flow_index = None
                if obj_parent_item == file_item:
                    top_level_flow_index += 1
                    flow_index = top_level_flow_index
                object_severity = issue_severity_by_object_key.get(object_key, "")
                linked_missing = bool(obj.linked_file is not None and not obj.linked_file.exists())
                object_badge = self._tree_status_badge(severity=object_severity, missing=linked_missing)
                object_tags = self._tree_tags_for_object(obj) + self._tree_status_tags(
                    severity=object_severity,
                    missing=linked_missing,
                )
                obj_item = self.startup_tree.insert(
                    obj_parent_item,
                    "end",
                    text=object_badge + self._tree_label_for_object(obj, flow_index),
                    values=(self._tree_summary_for_object(obj),),
                    open=("object", object_key) in expanded_keys,
                    tags=object_tags,
                )
                self.startup_item_map[obj_item] = ("object", obj)
                self.object_tree_items[object_key] = obj_item
                if obj.kind == "slave" and obj.slave_id is not None:
                    slave_items[obj.slave_id] = obj_item
                if obj.kind == "axis":
                    axis_items[obj.line] = obj_item
                if obj.kind == "plc":
                    last_plc_item = obj_item
                    if obj.parent_plc_id is not None:
                        plc_items[obj.parent_plc_id] = obj_item
                    else:
                        for key, value in obj.details:
                            if key == "PLC_ID":
                                parsed_plc_id = _parse_int_value(value)
                                if parsed_plc_id is not None:
                                    plc_items[parsed_plc_id] = obj_item
                                break

                link_item = None
                if obj.linked_file is not None and not compact_view:
                    linked_path = obj.linked_file.resolve()
                    linked_severity = issue_severity_by_path.get(linked_path, "")
                    linked_dirty = path_is_dirty(linked_path)
                    linked_missing = not obj.linked_file.exists()
                    linked_badge = self._tree_status_badge(
                        severity=linked_severity,
                        dirty=linked_dirty,
                        missing=linked_missing,
                    )
                    linked_tags = ("node-link",) + self._tree_status_tags(
                        severity=linked_severity,
                        dirty=linked_dirty,
                        missing=linked_missing,
                    )
                    link_item = self.startup_tree.insert(
                        obj_item,
                        "end",
                        text=linked_badge + self._prefixed_tree_text("↗", "File"),
                        values=(self._relative_display(obj.linked_file),),
                        open=("linked-file", object_key) in expanded_keys,
                        tags=linked_tags,
                    )
                    self.startup_item_map[link_item] = ("linked-file", obj)
                    self.linked_file_tree_items.setdefault(obj.linked_file.resolve(), []).append(link_item)
                    self.linked_file_item_by_object_key[object_key] = link_item

                detail_skip = set()
                if obj.linked_file is not None:
                    detail_skip.add("FILE")
                if obj.command_details and not compact_view:
                    command_group_item = self.startup_tree.insert(
                        obj_item,
                        "end",
                        text=self._prefixed_tree_text("≡", "Macros"),
                        values=("{} macro(s)".format(len(obj.command_details)),),
                        open=("detail-group", object_key) in expanded_keys,
                        tags=("group-command",),
                    )
                    self.startup_item_map[command_group_item] = ("detail-group", obj)
                    for key, value in obj.command_details:
                        detail_skip.add(key)
                        detail_item = self.startup_tree.insert(
                            command_group_item,
                            "end",
                            text=self._prefixed_tree_text("·", key),
                            values=(value,),
                            tags=("node-detail",),
                        )
                        self.startup_item_map[detail_item] = ("detail", obj)

                if obj.linked_file_details and not compact_view:
                    linked_parent_item = link_item if link_item is not None else obj_item
                    linked_group_item = self.startup_tree.insert(
                        linked_parent_item,
                        "end",
                        text=self._prefixed_tree_text("≡", "Macros"),
                        values=("{} macro(s)".format(len(obj.linked_file_details)),),
                        open=("linked-detail-group", object_key) in expanded_keys,
                        tags=("group-linked",),
                    )
                    self.startup_item_map[linked_group_item] = ("linked-detail-group", obj)
                    for key, value in obj.linked_file_details:
                        detail_skip.add(key)
                        detail_item = self.startup_tree.insert(
                            linked_group_item,
                            "end",
                            text=self._prefixed_tree_text("·", key),
                            values=(value,),
                            tags=("node-link",),
                        )
                        self.startup_item_map[detail_item] = ("linked-detail", obj)

                for key, value in obj.details:
                    if compact_view:
                        continue
                    if key in detail_skip:
                        continue
                    detail_item = self.startup_tree.insert(
                        obj_item,
                        "end",
                        text=self._prefixed_tree_text("·", key),
                        values=(value,),
                        tags=("node-detail",),
                    )
                    self.startup_item_map[detail_item] = ("detail", obj)

        target_item = self._find_tree_item_by_restore_key(selected_key)
        if target_item is None:
            target_item = file_items.get(startup_path.resolve())
        if target_item is not None:
            self.startup_tree.selection_set(target_item)
            self.startup_tree.focus(target_item)
            self.startup_tree.see(target_item)
        overview_prefix = "Grouped" if tree_view_mode == "objects" else "Objects"
        if filtered_view:
            self.tree_overview_var.set(
                "{}  •  {} shown / {} objects  •  {} slaves  •  {} axes  •  {} PLC".format(
                    overview_prefix,
                    visible_objects,
                    total_objects,
                    total_slaves,
                    total_axes,
                    total_plcs,
                )
            )
        else:
            self.tree_overview_var.set(
                "{}  •  {} objects  •  {} slaves  •  {} axes  •  {} PLC".format(
                    overview_prefix,
                    total_objects,
                    total_slaves,
                    total_axes,
                    total_plcs,
                )
            )
        self.tree_error_var.set("{} error{}".format(total_errors, "" if total_errors == 1 else "s"))
        self.tree_warning_var.set("{} warning{}".format(total_warnings, "" if total_warnings == 1 else "s"))
        self.tree_unsaved_var.set("{} unsaved".format(total_dirty))
        self.tree_missing_var.set("{} missing".format(total_missing))
        if self.tree_error_button is not None:
            self.tree_error_button.configure(state="normal" if total_errors else "disabled")
        if self.tree_warning_button is not None:
            self.tree_warning_button.configure(state="normal" if total_warnings else "disabled")
        if self.tree_unsaved_button is not None:
            self.tree_unsaved_button.configure(state="normal" if total_dirty else "disabled")
        if self.tree_missing_button is not None:
            self.tree_missing_button.configure(state="normal" if total_missing else "disabled")

    def _relative_display(self, path: Path) -> str:
        if self.ecmccfg_root is not None:
            try:
                return str(path.resolve().relative_to(self.ecmccfg_root.resolve()))
            except ValueError:
                pass
        startup_value = self.startup_var.get().strip()
        if startup_value:
            try:
                return str(path.resolve().relative_to(Path(startup_value).expanduser().resolve().parent))
            except ValueError:
                pass
        return str(path)

    def _ordered_param_rows(self, rows: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        priority = {
            "TYPE": 0,
            "TITLE": 1,
            "PATH": 2,
            "FILE": 3,
            "SOURCE": 4,
            "HW_DESC": 5,
            "SLAVE_ID": 6,
            "AXIS_ID": 7,
            "AX_NAME": 8,
            "ENC_SID": 9,
            "PLC_ID": 10,
            "COMP": 11,
            "COMP_S_ID": 12,
            "CH_ID": 13,
            "PLUGIN_ID": 14,
            "DS_ID": 15,
            "LUT_ID": 16,
            "CONFIG": 17,
            "LOCAL_CONFIG": 18,
            "COMMAND": 19,
            "MODULE": 20,
            "VERSION": 21,
            "RATE_MS": 22,
            "OBJECTS": 90,
            "PARENT_FILE": 91,
            "SOURCE_LINE": 92,
        }
        return sorted(rows, key=lambda item: (priority.get(item[0], 50), item[0]))

    def _param_row_tags(self, key: str) -> Tuple[str, ...]:
        primary_keys = {
            "FILE",
            "HW_DESC",
            "SLAVE_ID",
            "AXIS_ID",
            "AX_NAME",
            "ENC_SID",
            "PLC_ID",
            "COMP",
            "COMP_S_ID",
            "CH_ID",
            "PLUGIN_ID",
            "DS_ID",
            "LUT_ID",
            "CONFIG",
            "LOCAL_CONFIG",
            "COMMAND",
            "MODULE",
            "VERSION",
            "RATE_MS",
        }
        meta_keys = {"TYPE", "TITLE", "SOURCE", "PATH", "PARENT_FILE", "SOURCE_LINE", "OBJECTS"}
        if key in primary_keys:
            return ("param-primary",)
        if key in meta_keys:
            return ("param-meta",)
        return ()

    def _ordered_context_rows(self, rows: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        def priority_for(key: str) -> Tuple[int, str]:
            if key.startswith("Macro "):
                return (20, key)
            priority = {
                "Selection": 0,
                "Title": 1,
                "Category": 2,
                "Linked File": 3,
                "Path": 4,
                "File": 5,
                "Source": 6,
                "HW_DESC": 7,
                "Slave ID": 8,
                "Parent Slave": 9,
                "Command": 10,
                "Allowed Macros": 11,
                "Missing Required": 12,
                "Known Groups": 13,
                "Supported Components": 14,
                "EC_COMP_TYPE": 15,
                "PVT Axes": 16,
                "Objects": 90,
                "Editor File": 91,
                "Editor Type": 92,
            }
            return (priority.get(key, 50), key)

        return sorted(rows, key=lambda item: priority_for(item[0]))

    def _context_row_tags(self, key: str) -> Tuple[str, ...]:
        primary_keys = {
            "Selection",
            "Title",
            "Category",
            "Linked File",
            "Path",
            "File",
            "Source",
            "HW_DESC",
            "Slave ID",
            "Parent Slave",
            "Command",
        }
        support_keys = {
            "Allowed Macros",
            "Missing Required",
            "Known Groups",
            "Supported Components",
            "EC_COMP_TYPE",
            "PVT Axes",
        }
        meta_keys = {"Objects", "Editor File", "Editor Type"}
        if key.startswith("Macro "):
            return ("context-support",)
        if key in primary_keys:
            return ("context-primary",)
        if key in support_keys:
            return ("context-support",)
        if key in meta_keys:
            return ("context-meta",)
        return ()

    def _populate_param_tree(self, rows: List[Tuple[str, str]]) -> None:
        self.param_tree.delete(*self.param_tree.get_children(""))
        if not rows:
            rows = [("Selection", "No object selected")]
        for key, value in self._ordered_param_rows(rows):
            self.param_tree.insert("", "end", text=key, values=(value,), tags=self._param_row_tags(key))

    def _populate_context_tree(self, rows: List[Tuple[str, str]]) -> None:
        if self.context_tree is None:
            return
        self.context_tree.delete(*self.context_tree.get_children(""))
        if not rows:
            rows = [("Context", "Open a startup file or select an object")]
        for key, value in self._ordered_context_rows(rows):
            self.context_tree.insert("", "end", text=key, values=(value,), tags=self._context_row_tags(key))

    def _populate_resolved_text(self, text: str) -> None:
        if self.resolved_text is None:
            return
        self.resolved_text.configure(state=self.tk.NORMAL)
        self.resolved_text.delete("1.0", "end")
        self.resolved_text.insert("1.0", text)
        self.resolved_text.configure(state=self.tk.DISABLED)

    def _issues_for_entry(self, entry: Optional[Tuple[str, object]]) -> List[ValidationIssue]:
        if entry is None or self.latest_result is None:
            return []
        entry_type, payload = entry
        issues: List[ValidationIssue] = []
        if entry_type == "file":
            file_path = payload.path.resolve()
            for issue in self.latest_result.issues:
                if issue.source.resolve() == file_path:
                    issues.append(issue)
            return issues
        if not isinstance(payload, StartupObject):
            return issues

        obj = payload
        source_path = obj.source.resolve()
        linked_path = obj.linked_file.resolve() if obj.linked_file is not None else None
        for issue in self.latest_result.issues:
            issue_source = issue.source.resolve()
            if issue_source == source_path and issue.line == obj.line:
                issues.append(issue)
                continue
            if linked_path is not None and issue_source == linked_path:
                issues.append(issue)
                continue
            if issue_source == source_path and obj.kind in issue.message.lower():
                issues.append(issue)
        return issues

    def _missing_required_command_macros(self, obj: StartupObject) -> List[str]:
        script_name = self._module_script_name_for_object(obj)
        if not script_name:
            return []
        macro_spec = self.inventory.module_macro_specs.get(script_name)
        if macro_spec is None or not macro_spec.required:
            return []
        current_keys = set(self._current_object_macro_map(obj))
        return sorted(key for key in macro_spec.required if key not in current_keys)

    def _unresolved_linked_file_macros(self, obj: StartupObject) -> List[str]:
        return sorted(key for key, value in obj.linked_file_details if str(value).strip() == "<unresolved>")

    def _axis_group_names_for_source(self, source: Path) -> List[str]:
        groups: Set[str] = set()
        if self.latest_startup_tree is None:
            return []
        global_macros = self._startup_known_macro_map()
        resolved_source = source.resolve()
        for file_node in self.latest_startup_tree.files:
            if file_node.path.resolve() != resolved_source:
                continue
            for obj in file_node.objects:
                if obj.kind != "axis" or obj.linked_file is None:
                    continue
                yaml_text = _read_text_from_buffers(obj.linked_file, self.file_buffers)
                if yaml_text is None:
                    continue
                macro_scope = dict(global_macros)
                for key, value in obj.command_details:
                    macro_scope[key] = value
                for key, value in obj.linked_file_details:
                    macro_scope[key] = value
                expanded_yaml = _expand_text_macros(yaml_text, macro_scope)
                for entry in _parse_simple_yaml_paths(expanded_yaml):
                    if entry.path == "axis.group" and entry.value is not None:
                        group_name = _normalize_value(entry.value)
                        if group_name:
                            groups.add(group_name)
        return sorted(groups)

    def _pvt_axis_titles_for_source(self, source: Path) -> List[str]:
        titles: List[str] = []
        if self.latest_startup_tree is None:
            return titles
        global_macros = self._startup_known_macro_map()
        resolved_source = source.resolve()
        for file_node in self.latest_startup_tree.files:
            if file_node.path.resolve() != resolved_source:
                continue
            for obj in file_node.objects:
                if obj.kind != "axis" or obj.linked_file is None:
                    continue
                yaml_text = _read_text_from_buffers(obj.linked_file, self.file_buffers)
                if yaml_text is None:
                    continue
                macro_scope = dict(global_macros)
                for key, value in obj.command_details:
                    macro_scope[key] = value
                for key, value in obj.linked_file_details:
                    macro_scope[key] = value
                expanded_yaml = _expand_text_macros(yaml_text, macro_scope)
                parsed_entries = _parse_simple_yaml_paths(expanded_yaml)
                has_pvt = any(
                    entry.path in {"axis.pvt", "epics.motorRecord.pvt"}
                    or entry.path.startswith("axis.pvt.")
                    or entry.path.startswith("epics.motorRecord.pvt.")
                    for entry in parsed_entries
                )
                if has_pvt:
                    titles.append(obj.title)
        return titles

    def _axis_objects_for_source(self, source: Path) -> List[StartupObject]:
        objects: List[StartupObject] = []
        if self.latest_startup_tree is None:
            return objects
        resolved_source = source.resolve()
        for file_node in self.latest_startup_tree.files:
            if file_node.path.resolve() != resolved_source:
                continue
            for obj in file_node.objects:
                if obj.kind == "axis":
                    objects.append(obj)
        return objects

    def _find_axis_object_by_title(self, source: Path, title: str) -> Optional[StartupObject]:
        normalized_title = str(title).strip()
        if not normalized_title:
            return None
        for obj in self._axis_objects_for_source(source):
            if obj.title == normalized_title:
                return obj
        return None

    def _help_issue_action_for_entry(
        self,
        issue: ValidationIssue,
        entry: Optional[Tuple[str, object]],
    ) -> Optional[Tuple[str, str, object]]:
        if entry is None or entry[0] == "file" or not isinstance(entry[1], StartupObject):
            return None
        obj = entry[1]
        message = issue.message
        same_object_issue = issue.source.resolve() == obj.source.resolve() and issue.line == obj.line

        missing_macro_match = re.search(r"Missing required macro '([^']+)'", message)
        if missing_macro_match and same_object_issue and self._selected_inline_macro_context() is not None:
            return ("Add Macro", "add_macro", missing_macro_match.group(1))

        if (
            "Missing " in message and "reference:" in message
        ) or "Missing hardware config" in message or "Missing linked file" in message:
            if self._is_tree_entry_editable(entry):
                preferred_field = ""
                if "Missing file reference:" in message or "Missing linked file" in message:
                    preferred_field = "FILE"
                elif "Missing config reference:" in message or "Missing hardware config" in message:
                    preferred_field = "CONFIG"
                elif "Missing local_config reference:" in message:
                    preferred_field = "LOCAL_CONFIG"
                return ("Edit", "edit_field", (obj, preferred_field))

        if ("MST_GRP_NAME" in message or "SLV_GRP_NAME" in message) and obj.kind == "master_slave_sm":
            axis_objects = self._axis_objects_for_source(obj.source)
            if axis_objects:
                return ("Jump Axis", "jump_object", axis_objects[0])
            if self._is_tree_entry_editable(entry):
                preferred_field = "MST_GRP_NAME" if "MST_GRP_NAME" in message else "SLV_GRP_NAME"
                return ("Edit", "edit_field", (obj, preferred_field))

        if "Duplicate axis.id" in message or "Duplicate epics.name" in message:
            if obj.kind == "axis":
                match = re.search(r"for '([^']+)' and '([^']+)'", message)
                if match:
                    first_title, second_title = match.groups()
                    other_title = first_title if second_title == obj.title else second_title
                    other_axis = self._find_axis_object_by_title(obj.source, other_title)
                    if other_axis is not None:
                        return ("Jump Axis", "jump_object", other_axis)
                if obj.linked_file is not None:
                    return ("Open File", "open_linked", obj)

        if obj.linked_file is not None and issue.source.resolve() == obj.linked_file.resolve():
            return ("Open File", "open_linked", obj)

        return None

    def _help_suggestions_for_entry(self, entry: Optional[Tuple[str, object]]) -> List[Tuple[str, Optional[str]]]:
        if entry is None:
            return [("Select an object to see targeted suggestions.", None)]

        entry_type, payload = entry
        suggestions: List[Tuple[str, Optional[str]]] = []
        if entry_type == "file":
            suggestions.append(("Action: Validate the startup file", "validate"))
            suggestions.append(("Use the tree flow order to review top-level execution from top to bottom.", None))
            return suggestions
        if not isinstance(payload, StartupObject):
            suggestions.append(("Action: Open startup file", "open_linked"))
            suggestions.append(("Use grouped view to scan by category, or switch back to Flow to inspect execution order.", None))
            return suggestions

        obj = payload
        detail_map = self._object_detail_map(obj)
        if obj.linked_file is not None:
            suggestions.append(("Action: Open linked file", "open_linked"))
            if not obj.linked_file.exists():
                suggestions.append(("The linked file is missing. Fix the FILE path or create the file.", None))

        if self._is_tree_entry_editable(entry):
            suggestions.append(("Action: Open full edit", "edit"))

        missing_required_macros = self._missing_required_command_macros(obj)
        if missing_required_macros and self._selected_inline_macro_context() is not None:
            suggestions.append(("Action: Add missing command macro", "add_macro"))
        if self._selected_inline_macro_context() is not None and not missing_required_macros:
            suggestions.append(("Action: Add macro", "add_macro"))

        if self.startup_var.get().strip():
            suggestions.append(("Action: Validate startup file", "validate"))

        if missing_required_macros:
            suggestions.append(("Required command macros still missing: {}".format(", ".join(missing_required_macros)), None))
        unresolved_linked_macros = self._unresolved_linked_file_macros(obj)
        if unresolved_linked_macros:
            suggestions.append(("Linked-file macros still unresolved: {}".format(", ".join(unresolved_linked_macros)), None))
        allowed_macros = self._available_command_macro_names(obj)
        if allowed_macros:
            preview = ", ".join(allowed_macros[:6])
            if len(allowed_macros) > 6:
                preview += ", ..."
            suggestions.append(("Allowed command macros: {}".format(preview), None))

        if obj.kind == "slave":
            hw_desc = detail_map.get("HW_DESC", "").strip()
            if hw_desc:
                comp_hw_type = self.inventory.hardware_component_types.get(hw_desc, hw_desc)
                support_map = self.inventory.component_support.get(comp_hw_type, {})
                if support_map:
                    suggestions.append(
                        (
                            "Supported components for {}: {}".format(
                                hw_desc,
                                ", ".join(sorted(support_map.keys())[:6]),
                            ),
                            None,
                        )
                    )
        elif obj.kind == "axis":
            if detail_map.get("DRV_SID"):
                suggestions.append(("Use Resolved view to verify DRV_SID/ENC_SID macros before saving.", None))
            if obj.linked_file is not None:
                suggestions.append(("Axis YAML can be reused. Check AX_NAME and AXIS_ID to avoid duplicates.", None))
        elif obj.kind == "slave_config":
            suggestions.append(("Slave config normally belongs directly under the slave it configures.", None))
            if detail_map.get("HW_DESC"):
                config_values = self._available_hardware_config_values(detail_map.get("HW_DESC", ""))
                if config_values:
                    preview = ", ".join(config_values[:6])
                    if len(config_values) > 6:
                        preview += ", ..."
                    suggestions.append(("Known config suffixes for {}: {}".format(detail_map.get("HW_DESC", ""), preview), None))
        elif obj.kind == "configured_axis":
            suggestions.append(("Open the linked axis config file to inspect the parameters applied before addAxis.cmd.", None))
            if detail_map.get("CFG_MACROS"):
                suggestions.append(("Check CFG_MACROS carefully. Invalid payloads are validated but not auto-corrected.", None))
        elif obj.kind == "apply_config":
            suggestions.append(("Run validation after applyConfig placement to confirm bus objects are in the intended order.", None))
            suggestions.append(("applyConfig should normally come after slave and axis setup, before app mode.", None))
        elif obj.kind == "master_slave_sm":
            known_groups = self._axis_group_names_for_source(obj.source)
            if known_groups:
                suggestions.append(("Known axis groups in this startup file: {}".format(", ".join(known_groups[:8])), None))
            suggestions.append(("Check master and slave group names against the configured axis groups before saving.", None))
        elif obj.kind == "subst_config":
            suggestions.append(("Use the linked substitution file to review generated axes and macros before execution.", None))
            if detail_map.get("MACROS"):
                suggestions.append(("Validate the substitution macro payload after edits to catch malformed segments.", None))
        elif obj.kind == "pvt_controller":
            pvt_axes = self._pvt_axis_titles_for_source(obj.source)
            if pvt_axes:
                preview = ", ".join(pvt_axes[:4])
                if len(pvt_axes) > 4:
                    preview += ", ..."
                suggestions.append(("Axes with PVT support in this startup file: {}".format(preview), None))
            suggestions.append(("Use a valid EtherCAT trigger entry if hardware triggering is enabled.", None))
            if not detail_map.get("TRG_EC_ENTRY"):
                suggestions.append(("Without TRG_EC_ENTRY the controller relies on software triggering only.", None))
        elif obj.kind == "lut":
            suggestions.append(("Open the linked LUT file to verify the curve data and LUT_ID.", None))
            suggestions.append(("Keep LUT_ID stable if PLCs or other objects refer to this lookup table later.", None))
        elif obj.kind == "encoder":
            suggestions.append(("Verify encoder slave and channel macros against the linked YAML.", None))
        elif obj.kind == "component":
            suggestions.append(("Validate after edits to confirm component support for the selected slave.", None))
        elif obj.kind == "ecmc_command":
            suggestions.append(("Open full edit to use parsed ECMC syntax help and parameter guidance.", None))
        elif obj.kind in {"plc", "plcvar_analog", "plcvar_binary"}:
            suggestions.append(("Use EC Help in the editor to pick valid EtherCAT entries in PLC content.", None))

        issues = self._issues_for_entry(entry)
        if issues:
            suggestions.insert(0, ("This selection has {} validation issue(s). Double-click a problem above to jump.".format(len(issues)), None))
        if not suggestions:
            suggestions.append(("No specific suggestions for this selection.", None))
        return suggestions

    def _suggestions_for_entry(self, entry: Optional[Tuple[str, object]]) -> List[str]:
        return [text for text, _action in self._help_suggestions_for_entry(entry)]

    def _populate_help_panel(self, entry: Optional[Tuple[str, object]] = None) -> None:
        if entry is None:
            entry = self._selected_startup_entry()
        self._update_help_header(entry)
        if self.help_issue_tree is not None:
            self.help_issue_item_map.clear()
            self.help_issue_action_map.clear()
            self.help_issue_tree.delete(*self.help_issue_tree.get_children(""))
            issues = self._issues_for_entry(entry)
            if not issues:
                item_id = self.help_issue_tree.insert("", "end", values=("INFO", "No problems for current selection", ""))
                self.help_issue_item_map[item_id] = ValidationIssue(
                    severity="info",
                    source=self.current_edit_path or Path("."),
                    line=1,
                    message="No problems for current selection",
                )
            else:
                for issue in issues:
                    action_info = self._help_issue_action_for_entry(issue, entry)
                    action_label = action_info[0] if action_info is not None else ""
                    item_id = self.help_issue_tree.insert(
                        "",
                        "end",
                        values=(issue.severity.upper(), issue.message, action_label),
                    )
                    self.help_issue_item_map[item_id] = issue
                    if action_info is not None:
                        self.help_issue_action_map[item_id] = (action_info[1], action_info[2])
        if self.help_suggestion_list is not None:
            self.help_suggestion_list.delete(0, self.tk.END)
            self.help_suggestion_actions = []
            for item, action in self._help_suggestions_for_entry(entry):
                self.help_suggestion_list.insert(self.tk.END, item)
                self.help_suggestion_actions.append(action)

    def _open_selected_help_issue(self, _event=None) -> str:
        if self.help_issue_tree is None:
            return "break"
        selected = self.help_issue_tree.selection()
        if not selected:
            return "break"
        item_id = selected[0]
        action_info = self.help_issue_action_map.get(item_id)
        if action_info is not None:
            action_name, payload = action_info
            if action_name == "add_macro":
                self._add_inline_macro(preferred_name=str(payload))
                return "break"
            if action_name == "edit":
                self._edit_selected_object()
                return "break"
            if action_name == "edit_field" and isinstance(payload, tuple) and len(payload) == 2:
                obj, preferred_field = payload
                if isinstance(obj, StartupObject):
                    target_item = self.object_tree_items.get(self._object_tree_key(obj))
                    if target_item is not None:
                        self.startup_tree.selection_set(target_item)
                        self.startup_tree.focus(target_item)
                        self.startup_tree.see(target_item)
                    self._edit_selected_object(preferred_field=preferred_field)
                return "break"
            if action_name == "open_linked":
                self._open_selected_object_file()
                return "break"
            if action_name == "jump_object" and isinstance(payload, StartupObject):
                target_item = self.object_tree_items.get(self._object_tree_key(payload))
                if target_item is not None:
                    self.startup_tree.selection_set(target_item)
                    self.startup_tree.focus(target_item)
                    self.startup_tree.see(target_item)
                    self._on_startup_tree_selected()
                return "break"
        issue = self.help_issue_item_map.get(item_id)
        if issue is None or issue.severity == "info":
            return "break"
        self._open_file_in_editor(issue.source, line=issue.line)
        return "break"

    def _run_selected_help_suggestion(self, _event=None) -> str:
        if self.help_suggestion_list is None:
            return "break"
        selection = self.help_suggestion_list.curselection()
        if not selection:
            return "break"
        index = int(selection[0])
        if index < 0 or index >= len(self.help_suggestion_actions):
            return "break"
        action = self.help_suggestion_actions[index]
        if action == "open_linked":
            self._open_selected_object_file()
        elif action == "edit":
            self._edit_selected_object()
        elif action == "add_macro":
            self._add_inline_macro()
        elif action == "validate":
            self._validate_current_project()
        return "break"

    def _quick_edit_fields_for_entry(self, entry: Optional[Tuple[str, object]]) -> Tuple[Optional[StartupObject], List[str]]:
        if entry is None or entry[0] == "file" or not isinstance(entry[1], StartupObject):
            return None, []
        obj = entry[1]
        editable_map = self._object_detail_map(obj)
        protected = {"TYPE", "TITLE", "SOURCE"}
        ordered_fields: List[str] = []
        if obj.linked_file is not None and "FILE" in editable_map:
            ordered_fields.append("FILE")
        for key, _value in obj.details:
            if key in editable_map and key not in protected and key not in ordered_fields:
                ordered_fields.append(key)
        for key, _value in obj.command_details:
            if key in editable_map and key not in protected and key not in ordered_fields:
                ordered_fields.append(key)
        for key, _value in obj.linked_file_details:
            if key in editable_map and key not in protected and key not in ordered_fields:
                ordered_fields.append(key)
        for key in sorted(editable_map):
            if key not in protected and key not in ordered_fields:
                ordered_fields.append(key)
        return obj, ordered_fields

    def _refresh_quick_edit_panel(self, entry: Optional[Tuple[str, object]] = None, selected_key: str = "") -> None:
        if entry is None:
            entry = self._selected_startup_entry()
        obj, fields = self._quick_edit_fields_for_entry(entry)
        self.quick_edit_fields = fields
        if self.quick_edit_frame is not None:
            if obj is not None and fields:
                if not self.quick_edit_frame.winfo_manager():
                    self.quick_edit_frame.pack(side=self.tk.BOTTOM, fill=self.tk.X, pady=(6, 0))
            elif self.quick_edit_frame.winfo_manager():
                self.quick_edit_frame.pack_forget()
        if self.quick_edit_key_combo is not None:
            self.quick_edit_key_combo.configure(values=fields)
        state = "normal" if obj is not None and bool(fields) else "disabled"
        if self.quick_edit_key_combo is not None:
            self.quick_edit_key_combo.configure(state="readonly" if state == "normal" else "disabled")
        if self.quick_edit_value_entry is not None:
            self.quick_edit_value_entry.configure(state=state)
        if self.quick_edit_apply_button is not None:
            self.quick_edit_apply_button.configure(state=state)
        if self.quick_edit_open_button is not None:
            self.quick_edit_open_button.configure(state=state)

        if obj is None or not fields:
            self.quick_edit_key_var.set("")
            self.quick_edit_value_var.set("")
            self.quick_edit_hint_var.set("")
            return

        current_key = selected_key if selected_key in fields else self.quick_edit_key_var.get().strip()
        if current_key not in fields:
            current_key = fields[0]
        editable_map = self._object_detail_map(obj)
        self.quick_edit_key_var.set(current_key)
        self.quick_edit_value_var.set(str(editable_map.get(current_key, "")))
        self.quick_edit_hint_var.set("Apply updates this field directly on the selected object.")

    def _refresh_resolved_preview(self) -> None:
        if self.current_edit_path is not None:
            current_path = self.current_edit_path.resolve()
            if current_path in self.file_buffers:
                source_text = self.file_buffers[current_path]
            elif current_path.exists():
                source_text = _read_text(current_path)
            else:
                source_text = ""
            macro_map = self._editor_known_macro_map()
            expanded = _expand_text_macros(source_text, macro_map) if source_text else ""
            header = ["# Resolved view", "# File: {}".format(self._relative_display(current_path))]
            if macro_map:
                header.append(
                    "# Macros: {}".format(
                        ", ".join("{}={}".format(key, macro_map[key]) for key in sorted(macro_map))
                    )
                )
            self._populate_resolved_text("\n".join(header + ["", expanded]))
            return

        entry = self._selected_startup_entry()
        if entry is None or entry[0] == "file" or not isinstance(entry[1], StartupObject):
            self._populate_resolved_text("Open a file or select an object to see resolved values.")
            return
        obj = entry[1]
        macro_map = self._current_object_macro_map(obj)
        source_line = ""
        try:
            content = self.file_buffers.get(obj.source.resolve(), _read_text(obj.source))
            lines = content.splitlines()
            if 0 < obj.line <= len(lines):
                source_line = lines[obj.line - 1]
        except Exception:
            source_line = ""
        resolved_line = _expand_text_macros(source_line, macro_map) if source_line else ""
        self._populate_resolved_text(
            "# Resolved object\n# {}\n\n{}\n".format(obj.title, resolved_line or "No resolved content available.")
        )

    def _on_param_tree_selected(self, _event=None) -> None:
        selected = self.param_tree.selection()
        if not selected:
            self._refresh_quick_edit_panel()
            return
        item_id = selected[0]
        key = self.param_tree.item(item_id, "text")
        self._refresh_quick_edit_panel(selected_key=key)

    def _on_quick_edit_field_changed(self, _event=None) -> None:
        entry = self._selected_startup_entry()
        obj, fields = self._quick_edit_fields_for_entry(entry)
        if obj is None or not fields:
            return
        key = self.quick_edit_key_var.get().strip()
        if key not in fields:
            return
        editable_map = self._object_detail_map(obj)
        self.quick_edit_value_var.set(str(editable_map.get(key, "")))

    def _apply_quick_edit(self, _event=None) -> str:
        from tkinter import messagebox

        entry = self._selected_startup_entry()
        obj, fields = self._quick_edit_fields_for_entry(entry)
        if obj is None or not fields:
            return "break"
        key = self.quick_edit_key_var.get().strip()
        if key not in fields:
            messagebox.showinfo("Select field", "Choose a field to update first.")
            return "break"
        editable_map = self._object_detail_map(obj)
        updated_values = dict(editable_map)
        updated_values[key] = self.quick_edit_value_var.get()
        if self._apply_direct_object_update(obj, updated_values):
            self._refresh_quick_edit_panel(selected_key=key)
        return "break"

    def _update_object_action_buttons(self, entry: Optional[Tuple[str, object]] = None) -> None:
        if entry is None:
            entry = self._selected_startup_entry()
        editable_state = "disabled"
        macro_state = "disabled"
        open_state = "disabled"
        copy_state = "disabled"
        paste_state = "disabled"
        delete_state = "disabled"
        move_up_state = "disabled"
        move_down_state = "disabled"
        hint = "Select an object to edit, open a linked file, or add a macro."
        if entry is not None:
            entry_type, payload = entry
            if self._is_tree_entry_editable(entry):
                editable_state = "normal"
            if self._can_open_tree_entry_file(entry):
                open_state = "normal"
            if entry_type == "object":
                copy_state = "normal"
                delete_state = "normal"
                move_up_state = "normal" if self._can_move_selected_object(-1) else "disabled"
                move_down_state = "normal" if self._can_move_selected_object(1) else "disabled"
            if entry_type in {"object", "file"} and self.copied_object_text:
                paste_state = "normal"
            if self._selected_inline_macro_context() is not None:
                macro_state = "normal"
            if entry_type == "file":
                hint = "Open the file, filter the tree, or paste copied objects into this startup file."
            elif entry_type == "object":
                actions: List[str] = []
                if editable_state == "normal":
                    actions.append("Edit")
                if open_state == "normal":
                    actions.append("Open linked file")
                if macro_state == "normal":
                    actions.append("Add macro")
                if copy_state == "normal":
                    actions.append("Copy")
                if delete_state == "normal":
                    actions.append("Remove")
                if move_up_state == "normal" or move_down_state == "normal":
                    actions.append("Move")
                if actions:
                    hint = "Actions: {}.".format(" • ".join(actions))
            elif entry_type in {"linked-file", "linked-detail", "linked-detail-group"}:
                hint = "Open the linked file or inspect macros applied to it."
            elif entry_type == "category-group":
                hint = "Use this group to scan related objects quickly."
        if self.edit_object_button is not None:
            self.edit_object_button.configure(state=editable_state)
        if self.add_macro_button is not None:
            self.add_macro_button.configure(state=macro_state)
        if self.open_object_file_button is not None:
            self.open_object_file_button.configure(state=open_state)
        if self.context_open_button is not None:
            self.context_open_button.configure(state=open_state)
        if self.help_open_button is not None:
            self.help_open_button.configure(state=open_state)
        if self.copy_object_button is not None:
            self.copy_object_button.configure(state=copy_state)
        if self.paste_object_button is not None:
            self.paste_object_button.configure(state=paste_state)
        if self.delete_object_button is not None:
            self.delete_object_button.configure(state=delete_state)
        if self.move_up_button is not None:
            self.move_up_button.configure(state=move_up_state)
        if self.move_down_button is not None:
            self.move_down_button.configure(state=move_down_state)
        if self.context_edit_button is not None:
            self.context_edit_button.configure(state=editable_state)
        if self.help_edit_button is not None:
            self.help_edit_button.configure(state=editable_state)
        if self.context_macro_button is not None:
            self.context_macro_button.configure(state=macro_state)
        if self.help_macro_button is not None:
            self.help_macro_button.configure(state=macro_state)
        if self.help_validate_button is not None:
            self.help_validate_button.configure(state="normal" if self.latest_startup_tree is not None else "disabled")
        self.object_action_hint_var.set(hint)

    def _can_open_tree_entry_file(self, entry: Optional[Tuple[str, object]]) -> bool:
        return self._tree_entry_open_target(entry) is not None

    def _tree_entry_open_target(
        self, entry: Optional[Tuple[str, object]]
    ) -> Optional[Tuple[Path, Optional[int], Optional[str]]]:
        if entry is None:
            return None
        entry_type, payload = entry
        if entry_type == "file":
            return (payload.path, payload.parent_line, None)
        if entry_type == "category-group":
            file_path, _category, _count = payload
            return (file_path, None, None)
        if not isinstance(payload, StartupObject):
            return None
        obj = payload
        if entry_type in {"linked-file", "linked-detail", "linked-detail-group"}:
            if obj.linked_file is None:
                return None
            return (obj.linked_file, None, self._object_tree_key(obj))
        if entry_type in {"object", "detail", "detail-group"} and obj.linked_file is not None:
            return (obj.linked_file, None, self._object_tree_key(obj))
        return None

    def _is_tree_entry_editable(self, entry: Optional[Tuple[str, object]]) -> bool:
        if entry is None:
            return False
        entry_type, payload = entry
        if entry_type == "object":
            return payload.kind in self._editable_object_kinds()
        if entry_type in {"detail", "linked-detail", "linked-file"}:
            editable_map = self._object_detail_map(payload)
            if entry_type == "linked-file":
                return "FILE" in editable_map
            selected = self.startup_tree.selection()
            if not selected:
                return False
            key = self._tree_text_logical_name(self.startup_tree.item(selected[0], "text"))
            return key in editable_map
        return False

    def _context_rows_for_entry(self, entry_type: str, payload) -> List[Tuple[str, str]]:
        rows: List[Tuple[str, str]] = []
        if self.current_edit_path is not None:
            rows.append(("Editor File", self._relative_display(self.current_edit_path)))
            language = self._editor_language()
            if language:
                rows.append(("Editor Type", language))

        if entry_type == "file":
            file_node = payload
            rows.append(("Selection", "file"))
            rows.append(("Path", self._relative_display(file_node.path)))
            rows.append(("Objects", str(len(file_node.objects))))
            return rows
        if entry_type == "category-group":
            file_path, category, count = payload
            rows.append(("Selection", "group"))
            rows.append(("Category", category))
            rows.append(("File", self._relative_display(file_path)))
            rows.append(("Objects", str(count)))
            return rows

        obj = payload
        rows.append(("Selection", obj.kind))
        rows.append(("Title", obj.title))
        rows.append(("Source", "{}:{}".format(self._relative_display(obj.source), obj.line)))
        if obj.linked_file is not None:
            rows.append(("Linked File", self._relative_display(obj.linked_file)))
        if obj.slave_id is not None:
            rows.append(("Slave ID", str(obj.slave_id)))
        if obj.parent_slave_id is not None and obj.kind != "slave":
            rows.append(("Parent Slave", str(obj.parent_slave_id)))

        detail_map = self._object_detail_map(obj)
        hw_desc = detail_map.get("HW_DESC", "").strip()
        if hw_desc:
            rows.append(("HW_DESC", hw_desc))

        macro_map = {}
        if entry_type in {"linked-file", "linked-detail", "linked-detail-group"}:
            macro_map.update(self._startup_known_macro_map())
            for key, value in obj.linked_file_details:
                macro_map[key] = value
            for key, value in obj.command_details:
                macro_map.setdefault(key, value)
        else:
            macro_map = self._current_object_macro_map(obj)
        if macro_map:
            for key in sorted(macro_map):
                rows.append(("Macro {}".format(key), str(macro_map[key])))

        allowed_macros = self._available_command_macro_names(obj)
        missing_required_macros = self._missing_required_command_macros(obj)
        script_name = self._module_script_name_for_object(obj)
        if script_name:
            rows.append(("Command", script_name))
        if allowed_macros:
            rows.append(("Allowed Macros", ", ".join(allowed_macros)))
        if missing_required_macros:
            rows.append(("Missing Required", ", ".join(missing_required_macros)))

        if obj.kind in {"slave", "component"}:
            comp_hw_type = self.inventory.hardware_component_types.get(hw_desc, hw_desc) if hw_desc else ""
            if comp_hw_type:
                rows.append(("EC_COMP_TYPE", comp_hw_type))
                support_map = self.inventory.component_support.get(comp_hw_type, {})
                if support_map:
                    rows.append(("Supported Components", ", ".join(sorted(support_map.keys()))))
        elif obj.kind == "master_slave_sm":
            known_groups = self._axis_group_names_for_source(obj.source)
            if known_groups:
                rows.append(("Known Groups", ", ".join(known_groups)))
        elif obj.kind == "pvt_controller":
            pvt_axes = self._pvt_axis_titles_for_source(obj.source)
            if pvt_axes:
                rows.append(("PVT Axes", ", ".join(pvt_axes)))

        return rows

    def _refresh_context_panel(self, entry: Optional[Tuple[str, object]] = None) -> None:
        if entry is None:
            entry = self._selected_startup_entry()
        if entry is None:
            self.selection_header_var.set("No object selected")
            self._update_selection_badges(None)
            rows: List[Tuple[str, str]] = []
            if self.current_edit_path is not None:
                rows.append(("Editor File", self._relative_display(self.current_edit_path)))
                language = self._editor_language()
                if language:
                    rows.append(("Editor Type", language))
                linked_obj = self._linked_object_for_current_editor()
                if linked_obj is not None:
                    rows.append(("Linked Object", linked_obj.title))
                    for key, value in sorted(self._editor_known_macro_map().items()):
                        rows.append(("Macro {}".format(key), str(value)))
            self._populate_context_tree(rows)
            self._update_object_action_buttons(None)
            self._refresh_quick_edit_panel(None)
            self._refresh_resolved_preview()
            self._populate_help_panel(None)
            return
        self._populate_context_tree(self._context_rows_for_entry(*entry))
        self._update_object_action_buttons(entry)
        self._refresh_quick_edit_panel(entry)
        self._refresh_resolved_preview()
        self._populate_help_panel(entry)

    def _open_selected_object_file(self) -> None:
        entry = self._selected_startup_entry()
        target = self._tree_entry_open_target(entry)
        if target is None:
            return
        path, line, linked_object_key = target
        self._open_file_in_editor(path, line=line, linked_object_key=linked_object_key)

    def _show_existing_editor_location(
        self,
        path: Path,
        line: Optional[int] = None,
        linked_object_key: Optional[Tuple[Path, int, str, str]] = None,
    ) -> bool:
        resolved = path.resolve()
        if self.current_edit_path != resolved:
            return False
        self.current_edit_linked_object_key = linked_object_key
        self.editor_file_var.set(str(resolved))
        if line is not None and line > 0:
            self._highlight_editor_line(line)
            self._highlight_tree_target_line(line)
        return True

    def _show_tree_entry_in_editor(self, entry: Optional[Tuple[str, object]]) -> None:
        if entry is None:
            return
        entry_type, payload = entry
        if entry_type == "file":
            if self._show_existing_editor_location(payload.path, line=payload.parent_line):
                return
            self._open_file_in_editor(payload.path, line=payload.parent_line)
            return
        if entry_type == "category-group":
            file_path, _category, _count = payload
            if self._show_existing_editor_location(file_path):
                return
            self._open_file_in_editor(file_path)
            return
        obj = payload
        if entry_type in {"linked-file", "linked-detail", "linked-detail-group"}:
            if obj.linked_file is not None and obj.linked_file.exists():
                if self._show_existing_editor_location(
                    obj.linked_file,
                    linked_object_key=self._object_tree_key(obj),
                ):
                    return
                self._open_file_in_editor(obj.linked_file, linked_object_key=self._object_tree_key(obj))
            return
        if self._show_existing_editor_location(obj.source, line=obj.line):
            return
        self._open_file_in_editor(obj.source, line=obj.line)

    def _file_browser_root_for_startup(self, startup_path: Path) -> Path:
        return startup_path.resolve().parent

    def _iter_file_browser_children(self, path: Path) -> List[Path]:
        try:
            children = sorted(
                path.iterdir(),
                key=lambda child: (not child.is_dir(), child.name.lower()),
            )
        except Exception:
            return []
        return [child for child in children if not child.name.startswith(".")]

    def _insert_file_browser_node(self, parent_item: str, path: Path) -> str:
        resolved = path.resolve()
        item_type = "DIR" if resolved.is_dir() else resolved.suffix.lower().lstrip(".").upper() or "FILE"
        item_id = self.file_browser_tree.insert(
            parent_item,
            "end",
            text=resolved.name,
            values=(item_type,),
            open=False,
        )
        self.file_browser_item_paths[item_id] = resolved
        self.file_browser_path_items[resolved] = item_id
        if resolved.is_dir() and self._iter_file_browser_children(resolved):
            self.file_browser_tree.insert(item_id, "end", text="")
        return item_id

    def _remove_file_browser_subtree_mappings(self, item_id: str) -> None:
        for child_item in self.file_browser_tree.get_children(item_id):
            self._remove_file_browser_subtree_mappings(child_item)
        child_path = self.file_browser_item_paths.pop(item_id, None)
        if child_path is not None:
            self.file_browser_path_items.pop(child_path, None)
            self.file_browser_loaded_dirs.discard(child_path)

    def _populate_file_browser_directory(self, item_id: str, path: Path) -> None:
        if self.file_browser_tree is None:
            return
        resolved = path.resolve()
        if resolved in self.file_browser_loaded_dirs:
            return
        for child_item in self.file_browser_tree.get_children(item_id):
            self._remove_file_browser_subtree_mappings(child_item)
        self.file_browser_tree.delete(*self.file_browser_tree.get_children(item_id))
        for child in self._iter_file_browser_children(resolved):
            self._insert_file_browser_node(item_id, child)
        self.file_browser_loaded_dirs.add(resolved)

    def _ensure_file_browser_path(self, path: Path) -> Optional[str]:
        if self.file_browser_tree is None or self.file_browser_root is None or self.file_browser_root_item is None:
            return None
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(self.file_browser_root)
        except ValueError:
            return None
        if relative.parts == ():
            return self.file_browser_root_item

        current_path = self.file_browser_root
        current_item = self.file_browser_root_item
        for part in relative.parts:
            self._populate_file_browser_directory(current_item, current_path)
            next_path = (current_path / part).resolve()
            next_item = self.file_browser_path_items.get(next_path)
            if next_item is None:
                return None
            if next_path.is_dir():
                self.file_browser_tree.item(next_item, open=True)
            current_path = next_path
            current_item = next_item
        return current_item

    def _populate_file_browser(self, startup_path: Path) -> None:
        if self.file_browser_tree is None:
            return
        root_path = self._file_browser_root_for_startup(startup_path)
        self.file_browser_root = root_path
        self.file_browser_item_paths.clear()
        self.file_browser_path_items.clear()
        self.file_browser_loaded_dirs.clear()
        self.file_browser_tree.delete(*self.file_browser_tree.get_children(""))

        root_label = root_path.name or str(root_path)
        root_item = self.file_browser_tree.insert(
            "",
            "end",
            text=root_label,
            values=("DIR",),
            open=True,
        )
        self.file_browser_item_paths[root_item] = root_path
        self.file_browser_path_items[root_path] = root_item
        self.file_browser_root_item = root_item
        self._populate_file_browser_directory(root_item, root_path)
        self.file_browser_tree.selection_set(root_item)
        self.file_browser_tree.focus(root_item)
        self.file_browser_tree.see(root_item)

    def _sync_file_browser_selection(self, path: Optional[Path]) -> None:
        if self.file_browser_tree is None or path is None:
            return
        item_id = self._ensure_file_browser_path(path)
        if item_id is None:
            return
        current = self.file_browser_tree.selection()
        if current and current[0] == item_id:
            return
        self.file_browser_tree.selection_set(item_id)
        self.file_browser_tree.focus(item_id)
        self.file_browser_tree.see(item_id)

    def _on_file_browser_selected(self, _event=None) -> None:
        if self.file_browser_tree is None:
            return
        selected = self.file_browser_tree.selection()
        if not selected:
            return
        path = self.file_browser_item_paths.get(selected[0])
        if path is None or path.is_dir():
            return
        if self.current_edit_path == path.resolve():
            return
        self._open_file_in_editor(path)

    def _on_file_browser_open(self, _event=None) -> None:
        if self.file_browser_tree is None:
            return
        item_id = self.file_browser_tree.focus()
        if not item_id:
            return
        path = self.file_browser_item_paths.get(item_id)
        if path is None or not path.is_dir():
            return
        self._populate_file_browser_directory(item_id, path)

    def _selected_startup_entry(self) -> Optional[Tuple[str, object]]:
        selected = self.startup_tree.selection()
        if not selected:
            return None
        return self.startup_item_map.get(selected[0])

    def _close_startup_menu(self) -> None:
        try:
            self.startup_menu.unpost()
        except Exception:
            pass

    def _on_escape(self, _event=None) -> None:
        self._close_startup_menu()

    def _on_global_left_click(self, event=None) -> None:
        widget = getattr(event, "widget", None)
        if widget is self.startup_tree:
            self._close_startup_menu()
            return
        widget_name = ""
        try:
            widget_name = str(widget)
        except Exception:
            widget_name = ""
        if "menu" in widget_name.lower():
            return
        self._close_startup_menu()

    def _on_status_message_changed(self, *_args) -> None:
        message = self.status_var.get().strip()
        if not message or message == self._last_logged_status:
            return
        self._last_logged_status = message
        self._append_log_message(message)

    def _append_log_message(self, message: str) -> None:
        if self.log_text is None or not message.strip():
            return
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state=self.tk.NORMAL)
        if self.log_text.index("end-1c") != "1.0":
            self.log_text.insert("end", "\n")
        self.log_text.insert("end", "[{}] {}".format(timestamp, message.strip()))
        self.log_text.see("end")
        self.log_text.configure(state=self.tk.DISABLED)

    def _clear_activity_log(self) -> None:
        if self.log_text is None:
            return
        self.log_text.configure(state=self.tk.NORMAL)
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state=self.tk.DISABLED)
        self._last_logged_status = ""
        self._append_log_message("Activity log cleared")

    def _set_log_panel_visible(self, visible: bool) -> None:
        if self.log_pane is None or self.log_frame is None:
            return
        if visible and not self.log_visible:
            self.log_pane.add(self.log_frame, weight=2)
            self.log_visible = True
        elif not visible and self.log_visible:
            try:
                self.log_pane.forget(self.log_frame)
            except Exception:
                pass
            self.log_visible = False
        if self.log_toggle_button is not None:
            self.log_toggle_button.configure(text="Hide Results" if self.log_visible else "Show Results")

    def _hide_log_panel(self) -> None:
        self._set_log_panel_visible(False)

    def _selected_object_kind(self) -> str:
        entry = self._selected_startup_entry()
        if entry is None:
            return ""
        entry_type, payload = entry
        if entry_type == "file":
            return "file"
        if not isinstance(payload, StartupObject):
            return entry_type
        return payload.kind

    def _editable_object_kinds(self) -> Set[str]:
        return {
            "require",
            "master",
            "macro",
            "slave",
            "slave_config",
            "apply_config",
            "axis",
            "configured_axis",
            "encoder",
            "plc",
            "component",
            "plugin",
            "datastorage",
            "ecsdo",
            "ecdataitem",
            "master_slave_sm",
            "subst_config",
            "pvt_controller",
            "lut",
            "plcvar_analog",
            "plcvar_binary",
            "ecmc_command",
            "record_update_rate",
            "restore_record_update_rate",
        }

    def _module_script_name_for_object(self, obj: StartupObject) -> str:
        mapping = {
            "master": "addMaster.cmd",
            "slave": "addSlave.cmd",
            "slave_config": "applySlaveConfig.cmd",
            "apply_config": "applyConfig.cmd",
            "axis": "loadYamlAxis.cmd",
            "configured_axis": "configureAxis.cmd",
            "encoder": "loadYamlEnc.cmd",
            "plc": "loadPLCFile.cmd",
            "plugin": "loadPlugin.cmd",
            "datastorage": "addDataStorage.cmd",
            "component": "applyComponent.cmd",
            "ecsdo": "addEcSdoRT.cmd",
            "ecdataitem": "addEcDataItem.cmd",
            "master_slave_sm": "addMasterSlaveSM.cmd",
            "subst_config": "loadSubstConfig.cmd",
            "pvt_controller": "pvtControllerConfig.cmd",
            "lut": "loadLUTFile.cmd",
            "record_update_rate": "setRecordUpdateRate.cmd",
            "restore_record_update_rate": "restoreRecordUpdateRate.cmd",
        }
        if obj.kind == "require":
            module_name = dict(obj.details).get("MODULE", "")
            if module_name == "ecmccfg":
                return "startup.cmd"
        return mapping.get(obj.kind, "")

    def _selected_inline_macro_context(self) -> Optional[Tuple[str, StartupObject]]:
        entry = self._selected_startup_entry()
        if entry is None:
            return None
        entry_type, payload = entry
        if not isinstance(payload, StartupObject):
            return None
        if not self._module_script_name_for_object(payload):
            return None
        if payload.kind == "require":
            return ("command", payload)
        if entry_type in {"linked-file", "linked-detail", "linked-detail-group"}:
            return ("linked", payload)
        if entry_type in {"object", "detail", "detail-group"}:
            return ("command", payload)
        return None

    def _current_object_macro_map(self, obj: StartupObject) -> Dict[str, str]:
        resolved_target = obj.source.resolve()
        if resolved_target in self.file_buffers:
            content = self.file_buffers[resolved_target]
        elif resolved_target.exists():
            content = _read_text(resolved_target)
        else:
            return {}

        lines = content.splitlines()
        index = obj.line - 1
        if index < 0 or index >= len(lines):
            return {}
        if obj.kind == "require":
            _module_name, version, require_macro_pairs = _parse_require_invocation(lines[index])
            values = {key: value for key, value in require_macro_pairs}
            if version:
                values.setdefault("ECMC_VER", version)
            return values
        payload = _extract_script_call_macro_text(lines[index])
        pairs, _malformed = _parse_macro_payload(payload)
        return {key: value for key, value in pairs}

    def _available_command_macro_names(self, obj: StartupObject) -> List[str]:
        script_name = self._module_script_name_for_object(obj)
        if not script_name:
            return []
        macro_spec = self.inventory.module_macro_specs.get(script_name, MacroSpec(set(), set()))
        current_keys = set(self._current_object_macro_map(obj).keys())
        return sorted(key for key in macro_spec.allowed if key not in current_keys)

    def _prompt_inline_macro(
        self,
        obj: StartupObject,
        scope: str,
        preferred_name: str = "",
    ) -> Optional[Tuple[str, str]]:
        from tkinter import messagebox

        tk = self.tk
        ttk = self.ttk

        current_macros = self._current_object_macro_map(obj)
        available_names: List[str] = []
        if scope == "command":
            available_names = self._available_command_macro_names(obj)
            if not available_names:
                messagebox.showinfo(
                    "No macros available",
                    "All documented command macros for {} are already present.".format(obj.title),
                )
                return None

        dialog = tk.Toplevel(self.root)
        dialog.title("Add Macro")
        dialog.transient(self.root)
        dialog.withdraw()

        initial_name = preferred_name.strip().upper()
        if available_names:
            if initial_name not in available_names:
                initial_name = available_names[0]
        name_var = tk.StringVar(value=initial_name if initial_name else (available_names[0] if available_names else ""))
        value_var = tk.StringVar(value="")
        result: Dict[str, Optional[Tuple[str, str]]] = {"macro": None}
        next_row = 0

        if available_names:
            ttk.Label(dialog, text="Allowed macros").grid(row=next_row, column=0, sticky=tk.NW, padx=8, pady=4)
            allowed_text = tk.Text(
                dialog,
                width=52,
                height=min(8, max(2, (len(available_names) + 2) // 3)),
                wrap=tk.WORD,
                state=tk.NORMAL,
                relief=tk.FLAT,
                background=dialog.cget("background"),
            )
            allowed_text.grid(row=next_row, column=1, sticky=tk.EW, padx=8, pady=4)
            allowed_text.insert("1.0", ", ".join(available_names))
            allowed_text.configure(state=tk.DISABLED)
            next_row += 1

        ttk.Label(dialog, text="Macro name").grid(row=next_row, column=0, sticky=tk.W, padx=8, pady=4)
        if available_names:
            name_widget = ttk.Combobox(dialog, textvariable=name_var, values=available_names, width=48, state="readonly")
        else:
            name_widget = ttk.Entry(dialog, textvariable=name_var, width=52)
        name_widget.grid(row=next_row, column=1, sticky=tk.EW, padx=8, pady=4)
        next_row += 1

        ttk.Label(dialog, text="Macro value").grid(row=next_row, column=0, sticky=tk.W, padx=8, pady=4)
        value_widget = ttk.Entry(dialog, textvariable=value_var, width=52)
        value_widget.grid(row=next_row, column=1, sticky=tk.EW, padx=8, pady=4)
        next_row += 1

        def submit() -> None:
            name = name_var.get().strip().upper()
            value = value_var.get().strip()
            if not name:
                messagebox.showerror("Missing name", "Enter a macro name.", parent=dialog)
                return
            if not re.fullmatch(r"[A-Z0-9_]+", name):
                messagebox.showerror("Invalid name", "Macro names must match [A-Z0-9_]+.", parent=dialog)
                return
            if scope == "command" and name not in available_names:
                messagebox.showerror("Not allowed", "Macro '{}' is not allowed for this command.".format(name), parent=dialog)
                return
            if name in current_macros:
                messagebox.showerror("Already exists", "Macro '{}' is already present.".format(name), parent=dialog)
                return
            result["macro"] = (name, value)
            dialog.destroy()

        def cancel() -> None:
            dialog.destroy()

        button_frame = ttk.Frame(dialog)
        button_frame.grid(row=next_row, column=0, columnspan=2, sticky=tk.E, padx=8, pady=8)
        ttk.Button(button_frame, text="Cancel", command=cancel).pack(side=tk.RIGHT)
        ttk.Button(button_frame, text="Add", command=submit).pack(side=tk.RIGHT, padx=(0, 6))

        dialog.columnconfigure(1, weight=1)
        dialog.bind("<Escape>", lambda _event: cancel())
        dialog.bind("<Return>", lambda _event: submit())
        dialog.deiconify()
        dialog.wait_visibility()
        dialog.grab_set()
        name_widget.focus_set()
        self.root.wait_window(dialog)
        return result["macro"]

    def _render_updated_object_line(self, obj: StartupObject, macro_name: str, macro_value: str) -> str:
        resolved_target = obj.source.resolve()
        if resolved_target in self.file_buffers:
            content = self.file_buffers[resolved_target]
        elif resolved_target.exists():
            content = _read_text(resolved_target)
        else:
            raise IOError("Missing file: {}".format(resolved_target))

        lines = content.splitlines(True)
        index = obj.line - 1
        if index < 0 or index >= len(lines):
            raise IndexError("Line {} out of range in {}".format(obj.line, resolved_target))

        raw_line = lines[index]
        line = raw_line.rstrip("\r\n")
        leading_ws = re.match(r"\s*", line).group(0)
        command_name = _extract_command_name(line)
        command_target = _extract_script_target(line)
        if obj.kind == "require":
            module_name, version, require_macro_pairs = _parse_require_invocation(line)
            if not module_name:
                raise ValueError("Selected require line cannot accept inline macros.")
            if any(key == macro_name for key, _value in require_macro_pairs):
                raise ValueError("Macro '{}' already exists.".format(macro_name))
            if macro_name == "ECMC_VER" and version:
                raise ValueError("ECMC_VER is already defined by the require version token.")
            require_macro_pairs.append((macro_name, macro_value))
            payload = ", ".join(
                "{}={}".format(key, _quote_startup_value(value))
                for key, value in require_macro_pairs
            )
            version_part = " {}".format(version) if version else ""
            payload_part = ' "{}"'.format(payload) if payload else ""
            newline = "\n" if raw_line.endswith("\n") else ""
            return "{}require {}{}{}{}".format(leading_ws, module_name, version_part, payload_part, newline)
        if not command_name or not command_target:
            raise ValueError("Selected object line cannot accept inline macros.")

        payload_pairs, malformed = _parse_macro_payload(_extract_script_call_macro_text(line))
        if malformed:
            raise ValueError("Selected object line contains malformed macros.")
        if any(key == macro_name for key, _value in payload_pairs):
            raise ValueError("Macro '{}' already exists.".format(macro_name))
        payload_pairs.append((macro_name, macro_value))
        payload = ", ".join(
            "{}={}".format(key, _quote_startup_value(value))
            for key, value in payload_pairs
        )
        newline = "\n" if raw_line.endswith("\n") else ""
        return '{}{} {}, "{}"{}'.format(leading_ws, command_name, command_target, payload, newline)

    def _add_inline_macro(self, preferred_name: str = "") -> None:
        from tkinter import messagebox

        context = self._selected_inline_macro_context()
        if context is None:
            messagebox.showinfo("Invalid selection", "Select an object or macro section first.")
            return

        scope, obj = context
        macro = self._prompt_inline_macro(obj, scope, preferred_name=preferred_name)
        if macro is None:
            return

        try:
            new_line = self._render_updated_object_line(obj, macro[0], macro[1])
            self._rewrite_object_line(obj, new_line)
        except Exception as exc:
            messagebox.showerror("Add macro failed", str(exc))
            return

        self.status_var.set("Added macro {} to {}".format(macro[0], obj.title))
        self._refresh_startup_tree()

    def _add_startup_menu_item(self, menu, label: str, kind: str, before_selected: Optional[bool] = None) -> None:
        if before_selected is None:
            menu.add_command(label=label, command=lambda k=kind: self._insert_object_template(k))
            return
        menu.add_command(
            label=label,
            command=lambda k=kind, before=before_selected: self._insert_object_template(k, before_selected=before),
        )

    def _add_startup_menu_insert_group(self, menu, title: str, item_specs: List[Tuple[str, str, Optional[bool]]]) -> None:
        submenu = self.tk.Menu(menu, tearoff=0)
        for label, kind, before_selected in item_specs:
            self._add_startup_menu_item(submenu, label, kind, before_selected)
        menu.add_cascade(label=title, menu=submenu)

    def _add_startup_menu_position_group(
        self,
        menu,
        title: str,
        item_specs: List[Tuple[str, str, Optional[bool]]],
    ) -> None:
        before_menu = self.tk.Menu(menu, tearoff=0)
        after_menu = self.tk.Menu(menu, tearoff=0)
        for label, kind, _before_selected in item_specs:
            self._add_startup_menu_item(before_menu, label, kind, True)
            self._add_startup_menu_item(after_menu, label, kind, False)
        position_menu = self.tk.Menu(menu, tearoff=0)
        position_menu.add_cascade(label="Before", menu=before_menu)
        position_menu.add_cascade(label="After", menu=after_menu)
        menu.add_cascade(label=title, menu=position_menu)

    def _rebuild_startup_menu(self) -> None:
        self.startup_menu.delete(0, self.tk.END)
        entry = self._selected_startup_entry()
        selected_kind = self._selected_object_kind()
        entry_type = entry[0] if entry is not None else ""

        root_insert_items = [
            ("Require", "require", None),
            ("Slave", "slave", None),
            ("Slave Config", "slave_config", None),
            ("Apply Config", "apply_config", None),
            ("Axis", "axis", None),
            ("Configure Axis", "configured_axis", None),
            ("Macro", "macro", None),
            ("Master/Slave SM", "master_slave_sm", None),
            ("Subst Config", "subst_config", None),
            ("PVT Controller", "pvt_controller", None),
            ("LUT", "lut", None),
            ("Set Record Rate", "record_update_rate", None),
            ("Restore Record Rate", "restore_record_update_rate", None),
            ("ECMC Command", "ecmc_command", None),
            ("PLC", "plc", None),
            ("Plugin", "plugin", None),
            ("DataStorage", "datastorage", None),
            ("EcSdoRT", "ecsdo", None),
            ("EcDataItem", "ecdataitem", None),
        ]
        file_insert_items = [
            ("Add Require", "require", False),
            ("Add Slave", "slave", False),
            ("Add Slave Config", "slave_config", False),
            ("Apply Config", "apply_config", False),
            ("Add Axis", "axis", False),
            ("Configure Axis", "configured_axis", False),
            ("Add Macro", "macro", False),
            ("Add Master/Slave SM", "master_slave_sm", False),
            ("Add Subst Config", "subst_config", False),
            ("Add PVT Controller", "pvt_controller", False),
            ("Add LUT", "lut", False),
            ("Set Record Rate", "record_update_rate", False),
            ("Restore Record Rate", "restore_record_update_rate", False),
            ("Add ECMC Command", "ecmc_command", False),
            ("Add PLC", "plc", False),
            ("Add Plugin", "plugin", False),
            ("Add DataStorage", "datastorage", False),
            ("Add EcSdoRT", "ecsdo", False),
            ("Add EcDataItem", "ecdataitem", False),
        ]

        if entry is None:
            self._add_startup_menu_insert_group(self.startup_menu, "Add", file_insert_items)
            return

        if entry[0] == "file":
            self._add_startup_menu_insert_group(self.startup_menu, "Add", file_insert_items)
            return

        if self._selected_inline_macro_context() is not None:
            self.startup_menu.add_command(label="Add Macro", command=self._add_inline_macro)
            self.startup_menu.add_separator()

        if entry_type in {"object", "detail", "detail-group", "linked-file", "linked-detail", "linked-detail-group"}:
            self.startup_menu.add_command(label="Copy Macros", command=self._copy_selected_macros)
        if entry_type == "object":
            self.startup_menu.add_command(label="Copy Object", command=self._copy_selected_object)
            if self.copied_object_text:
                self.startup_menu.add_command(label="Paste Object", command=self._paste_copied_object)
            self.startup_menu.add_separator()
        elif entry_type in {"detail", "detail-group", "linked-file", "linked-detail", "linked-detail-group"}:
            self.startup_menu.add_separator()
        elif entry_type == "file" and self.copied_object_text:
            self.startup_menu.add_command(label="Paste Object", command=self._paste_copied_object)
            self.startup_menu.add_separator()

        if selected_kind in {"slave", "axis", "plc"}:
            child_menu = self.tk.Menu(self.startup_menu, tearoff=0)
            if selected_kind == "slave":
                self._add_startup_menu_item(child_menu, "Add Slave Config", "slave_config")
                self._add_startup_menu_item(child_menu, "Add Component", "component")
            elif selected_kind == "axis":
                self._add_startup_menu_item(child_menu, "Add Encoder", "encoder")
            elif selected_kind == "plc":
                self._add_startup_menu_item(child_menu, "Add PLC Analog", "plcvar_analog")
                self._add_startup_menu_item(child_menu, "Add PLC Binary", "plcvar_binary")
            self.startup_menu.add_cascade(label="Add Child", menu=child_menu)
        if selected_kind == "slave":
            self.startup_menu.add_command(label="Available EC Entries", command=self._show_selected_slave_ec_entries)

        online_actions = []
        if selected_kind in {"axis", "configured_axis"}:
            online_actions = [
                ("Axis Configuration", "start_axis.sh"),
                ("Controller Tuning", "start_cntrl.sh"),
                ("Motion", "start_mtn.sh"),
                ("ISO230", "start_iso230.sh"),
            ]
        elif selected_kind == "slave":
            online_actions = [("SDO Browser", "start_sdo.sh")]
        if online_actions:
            online_menu = self.tk.Menu(self.startup_menu, tearoff=0)
            for title, script in online_actions:
                online_menu.add_command(
                    label=title,
                    command=lambda script=script, title=title: self._open_selected_online_tool(script, title),
                )
            self.startup_menu.add_cascade(label="Online Tools", menu=online_menu)

        self._add_startup_menu_position_group(self.startup_menu, "Insert", root_insert_items)

        if selected_kind in self._editable_object_kinds():
            self.startup_menu.add_separator()
            self.startup_menu.add_command(label="Edit Object", command=self._edit_selected_object)
            self.startup_menu.add_command(label="Remove Object", command=self._remove_selected_object)

    def _on_startup_tree_right_click(self, event) -> str:
        row_id = self.startup_tree.identify_row(event.y)
        if row_id:
            self.startup_tree.selection_set(row_id)
            self.startup_tree.focus(row_id)
        self._rebuild_startup_menu()
        try:
            self.startup_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.startup_menu.grab_release()
        return "break"

    def _next_tree_id(self, kind: str, attr_name: str) -> str:
        max_value = -1
        if self.latest_startup_tree is None:
            return "0"
        for file_node in self.latest_startup_tree.files:
            for obj in file_node.objects:
                if obj.kind != kind:
                    continue
                for key, value in obj.details:
                    if key == attr_name:
                        parsed = _parse_int_value(value)
                        if parsed is not None:
                            max_value = max(max_value, parsed)
        return str(max_value + 1 if max_value >= 0 else 0)

    def _object_detail_map(self, obj: StartupObject) -> Dict[str, str]:
        values = dict(obj.details)
        for key, value in obj.command_details:
            values[key] = value
        for key, value in obj.linked_file_details:
            values[key] = value
        if obj.linked_file is not None and "FILE" not in values:
            values["FILE"] = self._relative_display(obj.linked_file)
        return values

    def _available_slave_hw_descs(self) -> List[str]:
        excluded_dirs = {"Encoders", "Motors", "Sensors"}
        allowed: List[str] = []
        for file_name, paths in self.inventory.hardware_configs.items():
            stem = Path(file_name).stem
            if not stem.lower().startswith("ecmc") or len(stem) <= 4:
                continue
            hw_desc = stem[4:]
            if hw_desc not in self.inventory.hardware_descs:
                continue
            exclude = False
            for path in paths:
                if self.inventory.ecmccfg_root is None:
                    continue
                try:
                    relative = path.resolve().relative_to((self.inventory.ecmccfg_root / "hardware").resolve())
                except Exception:
                    continue
                if relative.parts and relative.parts[0] in excluded_dirs:
                    exclude = True
                    break
            if not exclude:
                allowed.append(hw_desc)
        return sorted(set(allowed))

    def _available_hardware_config_values(self, hw_desc: str) -> List[str]:
        hw_desc = str(hw_desc or "").strip()
        if not hw_desc:
            return []
        prefix = "ecmc{}".format(hw_desc)
        values: List[str] = []
        for file_name in sorted(self.inventory.hardware_configs):
            stem = Path(file_name).stem
            if not stem.startswith(prefix):
                continue
            suffix = stem[len(prefix) :]
            if suffix:
                values.append(suffix)
        return sorted(set(values))

    def _available_ecmc_command_syntaxes(self) -> List[str]:
        syntaxes: List[str] = []
        for command_name in sorted(self.inventory.ecmc_command_definitions):
            for definition in self.inventory.ecmc_command_definitions.get(command_name, []):
                if definition.syntax and definition.syntax not in syntaxes:
                    syntaxes.append(definition.syntax)
        return syntaxes

    def _ecmc_command_hint(self, command_text: str) -> str:
        definitions = _lookup_ecmc_command_definitions(command_text, self.inventory)
        if not definitions:
            return "Unknown ECMC command"
        definition = definitions[0]
        parts: List[str] = []
        if definition.function_name:
            parts.append(definition.function_name)
        if definition.brief:
            parts.append(definition.brief)
        return " | ".join(parts) if parts else "Known ECMC command"

    def _startup_root_dir(self) -> Path:
        startup_value = self.startup_var.get().strip()
        if startup_value:
            startup_path = Path(startup_value).expanduser()
            if not startup_path.is_absolute():
                startup_path = startup_path.resolve()
            return startup_path.parent.resolve()
        return Path.cwd().resolve()

    def _candidate_project_files(self, suffixes: Set[str], limit: int = 200) -> List[str]:
        root_dir = self._startup_root_dir()
        candidates: List[str] = []
        seen: Set[str] = set()
        for path in root_dir.rglob("*"):
            if len(candidates) >= limit:
                break
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            try:
                relative = path.resolve().relative_to(root_dir)
                display = "./{}".format(relative.as_posix())
            except Exception:
                display = str(path.resolve())
            if display not in seen:
                seen.add(display)
                candidates.append(display)
        return sorted(candidates)

    def _known_object_values(self, kind: str, key_name: str) -> List[str]:
        values: Set[str] = set()
        if self.latest_startup_tree is None:
            return []
        for file_node in self.latest_startup_tree.files:
            for obj in file_node.objects:
                if obj.kind != kind:
                    continue
                for key, value in obj.details:
                    if key == key_name and str(value).strip():
                        values.add(str(value).strip())
        return sorted(values, key=lambda value: (_parse_int_value(value) is None, _parse_int_value(value) or 0, value))

    def _known_slave_ids(self) -> List[str]:
        return self._known_object_values("slave", "SLAVE_ID")

    def _known_plc_ids(self) -> List[str]:
        return self._known_object_values("plc", "PLC_ID")

    def _known_axis_ids(self) -> List[str]:
        return self._known_object_values("axis", "AXIS_ID")

    def _known_master_ids(self) -> List[str]:
        values = self._known_object_values("master", "MASTER_ID")
        return values or ["0"]

    def _known_plugin_ids(self) -> List[str]:
        return self._known_object_values("plugin", "PLUGIN_ID")

    def _known_datastorage_ids(self) -> List[str]:
        return self._known_object_values("datastorage", "DS_ID")

    def _filter_picker_values(self, values: List[str], current: str) -> List[str]:
        if not current:
            return list(values)
        lowered = current.lower()
        startswith_matches = [value for value in values if value.lower().startswith(lowered)]
        contains_matches = [value for value in values if lowered in value.lower() and value not in startswith_matches]
        return startswith_matches + contains_matches

    def _resolve_ecmc_numeric_token(self, token: str) -> Optional[int]:
        cleaned = token.strip()
        if not cleaned:
            return None
        macro_map = self._startup_known_macro_map()
        expanded = _expand_text_macros(cleaned, macro_map).strip()
        return _parse_int_value(expanded)

    def _ecmc_dynamic_param_kind(self, param_name: str) -> str:
        lowered = param_name.lower()
        if "entryidstring" in lowered or lowered in {"entryid", "entry_id"}:
            return "entry_id"
        if lowered in {"ecpath", "ecentrypathstring"} or "ecpath" in lowered:
            return "ec_path"
        return ""

    def _ecmc_slave_token_from_values(
        self,
        params: List[Tuple[str, str]],
        current_values: List[str],
    ) -> str:
        for index, (_param_type, param_name) in enumerate(params):
            lowered = param_name.lower()
            if any(token in lowered for token in {"slave", "slavepos", "slaveposition", "busposition"}):
                if index < len(current_values):
                    return current_values[index].strip()
        return ""

    def _ecmc_master_token_from_values(
        self,
        params: List[Tuple[str, str]],
        current_values: List[str],
    ) -> str:
        for index, (_param_type, param_name) in enumerate(params):
            if "master" in param_name.lower():
                if index < len(current_values):
                    return current_values[index].strip()
        known_master_ids = self._known_master_ids()
        return known_master_ids[0] if known_master_ids else "0"

    def _ecmc_entry_choices_for_slave_token(self, slave_token: str) -> List[str]:
        slave_id = self._resolve_ecmc_numeric_token(slave_token)
        if slave_id is None:
            return []
        hw_desc = self._startup_slave_hw_desc_map().get(slave_id, "")
        if not hw_desc:
            return []
        return sorted(self.inventory.hardware_entries.get(hw_desc, set()))

    def _ecmc_all_ec_path_choices(self, master_token: str = "", slave_filter: str = "") -> List[str]:
        master_id = self._resolve_ecmc_numeric_token(master_token)
        if master_id is None:
            master_id = 0
        paths: List[str] = []
        slave_map = self._startup_slave_hw_desc_map()
        for slave_id in sorted(slave_map):
            if slave_filter and str(slave_id) != slave_filter.strip():
                continue
            hw_desc = slave_map.get(slave_id, "")
            for entry_name in sorted(self.inventory.hardware_entries.get(hw_desc, set())):
                paths.append("ec{}.s{}.{}".format(master_id, slave_id, entry_name))
        return paths

    def _ecmc_ec_path_choices(self, current_value: str) -> List[str]:
        cleaned = current_value.strip()
        if not cleaned:
            return self._ecmc_all_ec_path_choices()
        match = re.match(r"(?P<prefix>ec(?P<master>[^.]+)\.s(?P<slave>[^.]+)\.)(?P<entry>[A-Za-z0-9_]*)$", cleaned)
        if not match:
            return self._filter_picker_values(self._ecmc_all_ec_path_choices(), cleaned)
        prefix = match.group("prefix")
        slave_token = match.group("slave")
        entry_prefix = match.group("entry")
        entries = self._ecmc_entry_choices_for_slave_token(slave_token)
        return [prefix + entry_name for entry_name in self._filter_picker_values(entries, entry_prefix)]

    def _parse_ecmc_command_signature(self, syntax: str) -> Tuple[str, List[Tuple[str, str]]]:
        cleaned = syntax.strip()
        if cleaned.startswith("Cfg."):
            cleaned = cleaned[4:]
        match = re.match(r"(?P<name>[A-Za-z_][A-Za-z0-9_?]*)\((?P<args>.*)\)$", cleaned)
        if not match:
            return cleaned.split("=", 1)[0].strip(), []
        params: List[Tuple[str, str]] = []
        for token in _split_top_level(match.group("args")):
            item = token.strip().lstrip(",").strip()
            if not item:
                continue
            parts = item.rsplit(" ", 1)
            if len(parts) == 2:
                param_type, param_name = parts[0].strip(), parts[1].strip()
            else:
                param_type, param_name = "", parts[0].strip()
            params.append((param_type, param_name))
        return match.group("name"), params

    def _split_ecmc_command_arguments(self, command_text: str) -> List[str]:
        cleaned = _strip_wrapper_pairs(_normalize_value(command_text)).strip()
        if cleaned.startswith("Cfg."):
            cleaned = cleaned[4:]
        start = cleaned.find("(")
        end = cleaned.rfind(")")
        if start < 0 or end < start:
            return []
        return [token.strip() for token in _split_top_level(cleaned[start + 1 : end])]

    def _ecmc_parameter_choices(self, command_name: str, param_name: str, param_type: str) -> List[str]:
        lowered_name = param_name.lower()
        lowered_type = param_type.lower()
        if "axis" in lowered_name:
            return self._known_axis_ids()
        if any(token in lowered_name for token in {"slave", "slavepos", "slaveposition", "busposition"}):
            return self._known_slave_ids()
        if "master" in lowered_name:
            return self._known_master_ids()
        if "plc" in lowered_name:
            return self._known_plc_ids()
        if "plugin" in lowered_name:
            return self._known_plugin_ids()
        if "storage" in lowered_name or lowered_name in {"ds_id", "dsid"}:
            return self._known_datastorage_ids()
        if "datatype" in lowered_name or lowered_name == "dt":
            return ["BIT", "U8", "S8", "U16", "S16", "U32", "S32", "U64", "S64", "F32", "F64"]
        if "bytesize" in lowered_name or lowered_name == "bits":
            return ["1", "2", "4", "8", "16", "32", "64"]
        if any(token in lowered_name for token in {"enable", "allow", "block", "use", "done"}):
            return ["0", "1"]
        if lowered_type in {"int", "uint16_t", "uint32_t", "uint8_t"} and lowered_name in {"value", "mode"}:
            return ["0", "1"]
        return []

    def _build_ecmc_command_text(self, syntax: str, arguments: List[str]) -> str:
        cleaned = syntax.strip()
        if cleaned.startswith("Cfg."):
            cleaned = cleaned[4:]
        match = re.match(r"(?P<name>[A-Za-z_][A-Za-z0-9_?]*)\((?P<args>.*)\)$", cleaned)
        if not match:
            return syntax.strip()
        return "Cfg.{}({})".format(match.group("name"), ",".join(arg.strip() for arg in arguments))

    def _default_insert_slave_id(self, target_path: Path, content: str, insert_line: int) -> str:
        objects, _nested = _extract_startup_objects_from_file(
            target_path.resolve(),
            content,
            self.inventory,
            self.file_buffers,
        )
        previous_slave_id: Optional[int] = None
        previous_slave_line = -1
        for obj in objects:
            if obj.kind != "slave" or obj.slave_id is None:
                continue
            if obj.line < insert_line and obj.line > previous_slave_line:
                previous_slave_line = obj.line
                previous_slave_id = obj.slave_id
        if previous_slave_id is None:
            return "0"
        return str(previous_slave_id + 1)

    def _selected_editable_object(self) -> Optional[StartupObject]:
        entry = self._selected_startup_entry()
        if entry is None:
            return None
        entry_type, payload = entry
        if entry_type == "file" or not isinstance(payload, StartupObject):
            return None
        return payload

    def _find_slave_object(self, source: Path, slave_id: Optional[int]) -> Optional[StartupObject]:
        if slave_id is None or self.latest_startup_tree is None:
            return None
        resolved_source = source.resolve()
        for file_node in self.latest_startup_tree.files:
            for obj in file_node.objects:
                if obj.kind != "slave" or obj.slave_id != slave_id:
                    continue
                if obj.source.resolve() == resolved_source:
                    return obj
        return None

    def _find_axis_object(self, source: Path, axis_id: str) -> Optional[StartupObject]:
        cleaned_axis_id = str(axis_id).strip()
        if not cleaned_axis_id or self.latest_startup_tree is None:
            return None
        resolved_source = source.resolve()
        for file_node in self.latest_startup_tree.files:
            for obj in file_node.objects:
                if obj.kind != "axis" or obj.source.resolve() != resolved_source:
                    continue
                if dict(obj.details).get("AXIS_ID", "").strip() == cleaned_axis_id:
                    return obj
        return None

    def _find_plc_object(self, source: Path, plc_id: str) -> Optional[StartupObject]:
        cleaned_plc_id = str(plc_id).strip()
        if not cleaned_plc_id or self.latest_startup_tree is None:
            return None
        resolved_source = source.resolve()
        for file_node in self.latest_startup_tree.files:
            for obj in file_node.objects:
                if obj.kind != "plc" or obj.source.resolve() != resolved_source:
                    continue
                if dict(obj.details).get("PLC_ID", "").strip() == cleaned_plc_id:
                    return obj
        return None

    def _select_tree_object(self, obj: StartupObject) -> bool:
        target_item = self.object_tree_items.get(self._object_tree_key(obj))
        if target_item is None:
            return False
        self.startup_tree.selection_set(target_item)
        self.startup_tree.focus(target_item)
        self.startup_tree.see(target_item)
        self._on_startup_tree_selected()
        return True

    def _context_slave_for_selected_entry(self) -> Optional[StartupObject]:
        entry = self._selected_startup_entry()
        if entry is None:
            return None
        entry_type, payload = entry
        if entry_type == "file" or not isinstance(payload, StartupObject):
            return None
        if payload.kind == "slave":
            return payload
        if payload.parent_slave_id is not None:
            return self._find_slave_object(payload.source, payload.parent_slave_id)
        return None

    def _copy_text_to_clipboard(self, text: str) -> None:
        cleaned = str(text).strip()
        if not cleaned:
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(cleaned)
            self.status_var.set("Copied to clipboard")
        except Exception:
            pass

    def _show_selected_slave_ec_entries(self) -> None:
        from tkinter import messagebox

        tk = self.tk
        ttk = self.ttk
        slave_obj = self._context_slave_for_selected_entry()
        if slave_obj is None or slave_obj.kind != "slave":
            messagebox.showinfo("Available EC Entries", "Select a slave object first.")
            return

        detail_map = dict(slave_obj.details)
        hw_desc = detail_map.get("HW_DESC", "").strip()
        slave_id = slave_obj.slave_id
        if slave_id is None:
            slave_id = _parse_int_value(detail_map.get("SLAVE_ID", ""))
        if not hw_desc:
            messagebox.showinfo("Available EC Entries", "The selected slave does not define HW_DESC.")
            return

        entry_names = sorted(self.inventory.hardware_entries.get(hw_desc, set()))
        if not entry_names:
            messagebox.showinfo(
                "Available EC Entries",
                "No hardware entry inventory is available for HW_DESC '{}'.".format(hw_desc),
            )
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Available EC Entries")
        dialog.transient(self.root)
        dialog.geometry("760x540")
        dialog.minsize(620, 420)
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(1, weight=1)

        master_values = self._known_master_ids()
        master_var = tk.StringVar(value=master_values[0] if master_values else "0")
        filter_var = tk.StringVar(value="")
        mode_var = tk.StringVar(value="path")
        hint_var = tk.StringVar(value="")

        header = ttk.Frame(dialog, padding=(10, 10, 10, 6))
        header.grid(row=0, column=0, sticky=tk.EW)
        header.columnconfigure(1, weight=1)
        ttk.Label(
            header,
            text="Slave {} | HW_DESC {}".format(slave_id if slave_id is not None else "?", hw_desc),
            style="PanelTitle.TLabel",
        ).grid(row=0, column=0, columnspan=4, sticky=tk.W)
        ttk.Label(header, text="Master").grid(row=1, column=0, sticky=tk.W, pady=(8, 0))
        master_box = ttk.Combobox(
            header,
            textvariable=master_var,
            values=master_values or ["0"],
            width=8,
            state="normal",
        )
        master_box.grid(row=1, column=1, sticky=tk.W, padx=(6, 12), pady=(8, 0))
        ttk.Label(header, text="Filter").grid(row=1, column=2, sticky=tk.W, pady=(8, 0))
        filter_entry = ttk.Entry(header, textvariable=filter_var, width=36)
        filter_entry.grid(row=1, column=3, sticky=tk.EW, padx=(6, 0), pady=(8, 0))
        mode_frame = ttk.Frame(header)
        mode_frame.grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(8, 0))
        ttk.Radiobutton(mode_frame, text="Full EC Path", variable=mode_var, value="path").pack(side=tk.LEFT)
        ttk.Radiobutton(mode_frame, text="Entry Name", variable=mode_var, value="entry").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Label(header, textvariable=hint_var, style="Hint.TLabel").grid(
            row=3, column=0, columnspan=4, sticky=tk.W, pady=(8, 0)
        )

        body = ttk.Frame(dialog, padding=(10, 0, 10, 10))
        body.grid(row=1, column=0, sticky=tk.NSEW)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        listbox = tk.Listbox(body, exportselection=False, activestyle="none")
        listbox.grid(row=0, column=0, sticky=tk.NSEW)
        scrollbar = ttk.Scrollbar(body, orient=tk.VERTICAL, command=listbox.yview)
        scrollbar.grid(row=0, column=1, sticky=tk.NS)
        listbox.configure(yscrollcommand=scrollbar.set)

        footer = ttk.Frame(dialog, padding=(10, 0, 10, 10))
        footer.grid(row=2, column=0, sticky=tk.EW)

        def display_values() -> List[str]:
            filtered_entries = self._filter_picker_values(entry_names, filter_var.get().strip())
            if mode_var.get() == "entry":
                return filtered_entries
            master_id = master_var.get().strip() or "0"
            if slave_id is None:
                return filtered_entries
            return ["ec{}.s{}.{}".format(master_id, slave_id, entry_name) for entry_name in filtered_entries]

        def selected_value() -> str:
            selection = listbox.curselection()
            if not selection:
                return ""
            return str(listbox.get(selection[0])).strip()

        def repopulate(*_args) -> None:
            previous = selected_value()
            values = display_values()
            listbox.delete(0, tk.END)
            for value in values:
                listbox.insert(tk.END, value)
            hint_var.set("{} entries".format(len(values)))
            if not values:
                return
            index = values.index(previous) if previous in values else 0
            listbox.selection_clear(0, tk.END)
            listbox.selection_set(index)
            listbox.activate(index)
            listbox.see(index)

        def copy_selected(_event=None) -> str:
            value = selected_value()
            if value:
                self._copy_text_to_clipboard(value)
            return "break"

        def copy_entry_name() -> None:
            value = selected_value()
            if not value:
                return
            self._copy_text_to_clipboard(value.rsplit(".", 1)[-1])

        ttk.Button(footer, text="Copy Selected", command=copy_selected).pack(side=tk.LEFT)
        ttk.Button(footer, text="Copy Entry Name", command=copy_entry_name).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(footer, text="Close", command=dialog.destroy).pack(side=tk.RIGHT)

        filter_var.trace_add("write", repopulate)
        master_var.trace_add("write", repopulate)
        mode_var.trace_add("write", repopulate)
        filter_entry.bind("<Escape>", lambda _event: dialog.destroy(), add="+")
        filter_entry.bind("<Return>", copy_selected, add="+")
        listbox.bind("<Double-Button-1>", copy_selected, add="+")
        listbox.bind("<Return>", copy_selected, add="+")
        listbox.bind("<Escape>", lambda _event: dialog.destroy(), add="+")

        repopulate()
        filter_entry.focus_set()

    def _context_slave_for_component_dialog(self) -> Optional[StartupObject]:
        entry = self._selected_startup_entry()
        if entry is None:
            return None
        entry_type, payload = entry
        if entry_type == "file" or not isinstance(payload, StartupObject):
            return None
        if payload.kind == "component":
            return self._find_slave_object(payload.source, payload.parent_slave_id)
        return self._context_slave_for_selected_entry()

    def _component_dialog_context(self, initial_values: Dict[str, str]) -> Dict[str, object]:
        slave_obj = self._context_slave_for_component_dialog()
        hw_desc = ""
        default_slave_id = initial_values.get("COMP_S_ID", "")
        if slave_obj is not None:
            hw_desc = dict(slave_obj.details).get("HW_DESC", "").strip()
            if not default_slave_id and slave_obj.slave_id is not None:
                default_slave_id = str(slave_obj.slave_id)
        comp_hw_type = initial_values.get("EC_COMP_TYPE", "").strip()
        if not comp_hw_type:
            comp_hw_type = self.inventory.hardware_component_types.get(hw_desc, hw_desc)
        support_map = self.inventory.component_support.get(comp_hw_type, {})
        supported_components = sorted(
            definition.name
            for definition in self.inventory.component_definitions.values()
            if definition.comp_type in support_map
        )
        initial_component = initial_values.get("COMP", "").strip()
        if initial_component and initial_component not in supported_components:
            supported_components.append(initial_component)
            supported_components.sort()
        return {
            "slave_obj": slave_obj,
            "hw_desc": hw_desc,
            "comp_hw_type": comp_hw_type,
            "default_slave_id": default_slave_id,
            "support_map": support_map,
            "supported_components": supported_components,
        }

    def _prompt_for_component_values(self, initial_values: Dict[str, str], mode: str = "add") -> Optional[str]:
        from tkinter import messagebox

        tk = self.tk
        ttk = self.ttk
        context = self._component_dialog_context(initial_values)
        hw_desc = str(context["hw_desc"])
        comp_hw_type = str(context["comp_hw_type"])
        support_map = dict(context["support_map"])
        supported_components = list(context["supported_components"])
        is_add_from_slave = context["slave_obj"] is not None and not initial_values.get("COMP", "").strip()

        if is_add_from_slave and self.inventory.component_support and not support_map:
            messagebox.showinfo(
                "No supported components",
                "No component support was found in ecmccomp for HW_DESC '{}' (EC_COMP_TYPE '{}').".format(
                    hw_desc or "<unknown>",
                    comp_hw_type or "<unset>",
                ),
            )
            return None

        action_label = "Edit" if mode == "edit" else "Add"
        dialog = tk.Toplevel(self.root)
        dialog.title("{} Component".format(action_label))
        dialog.transient(self.root)
        dialog.withdraw()

        comp_var = tk.StringVar(value=initial_values.get("COMP", supported_components[0] if supported_components else ""))
        ec_comp_type_var = tk.StringVar(value=comp_hw_type)
        comp_s_id_var = tk.StringVar(value=initial_values.get("COMP_S_ID", str(context["default_slave_id"])))
        ch_id_var = tk.StringVar(value=initial_values.get("CH_ID", "1"))
        macros_var = tk.StringVar(value=initial_values.get("MACROS", ""))
        slave_var = tk.StringVar(
            value="{} -> {}".format(hw_desc or "<unknown HW_DESC>", comp_hw_type or "<unset>")
            if hw_desc or comp_hw_type
            else "No slave selected"
        )
        supported_types_var = tk.StringVar(value="")
        component_type_var = tk.StringVar(value="")
        supported_macros_var = tk.StringVar(value="")
        channels_var = tk.StringVar(value="")
        warning_var = tk.StringVar(value="")
        result: Dict[str, Optional[str]] = {"command": None}

        ttk.Label(dialog, text="Slave").grid(row=0, column=0, sticky=tk.NW, padx=8, pady=4)
        ttk.Label(dialog, textvariable=slave_var, justify=tk.LEFT, wraplength=460).grid(
            row=0, column=1, sticky=tk.W, padx=8, pady=4
        )

        ttk.Label(dialog, text="EC_COMP_TYPE").grid(row=1, column=0, sticky=tk.W, padx=8, pady=4)
        ec_comp_type_widget = ttk.Combobox(
            dialog,
            textvariable=ec_comp_type_var,
            values=sorted(self.inventory.component_support.keys()),
            width=48,
        )
        ec_comp_type_widget.grid(row=1, column=1, sticky=tk.EW, padx=8, pady=4)

        ttk.Label(dialog, text="Supported types").grid(row=2, column=0, sticky=tk.NW, padx=8, pady=4)
        ttk.Label(dialog, textvariable=supported_types_var, justify=tk.LEFT, wraplength=460).grid(
            row=2, column=1, sticky=tk.W, padx=8, pady=4
        )

        ttk.Label(dialog, text="COMP").grid(row=3, column=0, sticky=tk.W, padx=8, pady=4)
        comp_widget = ttk.Combobox(dialog, textvariable=comp_var, values=supported_components, width=48)
        if supported_components:
            comp_widget.configure(state="readonly")
        comp_widget.grid(row=3, column=1, sticky=tk.EW, padx=8, pady=4)

        ttk.Label(dialog, text="Resolved type").grid(row=4, column=0, sticky=tk.NW, padx=8, pady=4)
        ttk.Label(dialog, textvariable=component_type_var, justify=tk.LEFT, wraplength=460).grid(
            row=4, column=1, sticky=tk.W, padx=8, pady=4
        )

        ttk.Label(dialog, text="COMP_S_ID").grid(row=5, column=0, sticky=tk.W, padx=8, pady=4)
        comp_s_id_widget = ttk.Entry(dialog, textvariable=comp_s_id_var, width=52)
        comp_s_id_widget.grid(row=5, column=1, sticky=tk.EW, padx=8, pady=4)

        ttk.Label(dialog, text="CH_ID").grid(row=6, column=0, sticky=tk.W, padx=8, pady=4)
        ch_id_widget = ttk.Entry(dialog, textvariable=ch_id_var, width=52)
        ch_id_widget.grid(row=6, column=1, sticky=tk.EW, padx=8, pady=4)

        ttk.Label(dialog, text="Allowed macros").grid(row=7, column=0, sticky=tk.NW, padx=8, pady=4)
        ttk.Label(dialog, textvariable=supported_macros_var, justify=tk.LEFT, wraplength=460).grid(
            row=7, column=1, sticky=tk.W, padx=8, pady=4
        )

        ttk.Label(dialog, text="Channels").grid(row=8, column=0, sticky=tk.NW, padx=8, pady=4)
        ttk.Label(dialog, textvariable=channels_var, justify=tk.LEFT, wraplength=460).grid(
            row=8, column=1, sticky=tk.W, padx=8, pady=4
        )

        ttk.Label(dialog, text="MACROS").grid(row=9, column=0, sticky=tk.W, padx=8, pady=4)
        macros_widget = ttk.Entry(dialog, textvariable=macros_var, width=52)
        macros_widget.grid(row=9, column=1, sticky=tk.EW, padx=8, pady=4)

        warning_label = ttk.Label(dialog, textvariable=warning_var, justify=tk.LEFT, foreground="#8b5e00", wraplength=460)
        warning_label.grid(row=10, column=0, columnspan=2, sticky=tk.W, padx=8, pady=(0, 4))

        def refresh_component_context(*_args) -> None:
            current_ec_comp_type = ec_comp_type_var.get().strip()
            current_support_map = self.inventory.component_support.get(current_ec_comp_type, {})
            type_names = sorted(current_support_map.keys())
            supported_types_var.set(", ".join(type_names) if type_names else "No component types found in ecmccomp")

            current_components = sorted(
                definition.name
                for definition in self.inventory.component_definitions.values()
                if definition.comp_type in current_support_map
            )
            current_component = comp_var.get().strip()
            if current_components:
                if current_component and current_component not in current_components:
                    comp_widget.configure(values=current_components + [current_component], state="normal")
                else:
                    comp_widget.configure(values=current_components, state="readonly")
                    if current_component not in current_components:
                        comp_var.set(current_components[0])
            else:
                comp_widget.configure(values=(), state="normal")

            component_name = comp_var.get().strip()
            definition = self.inventory.component_definitions.get(component_name)
            component_type = definition.comp_type if definition is not None else ""
            component_type_var.set(component_type or "Unknown component type")

            support = current_support_map.get(component_type) if component_type else None
            if support is not None and support.supported_macros:
                supported_macros_var.set(", ".join(sorted(support.supported_macros)))
            elif support is not None:
                supported_macros_var.set("(no special macros)")
            else:
                supported_macros_var.set("No macro information available")

            if support is not None and support.channel_count is not None:
                channels_var.set(str(support.channel_count))
            elif support is not None:
                channels_var.set("Unknown")
            else:
                channels_var.set("-")

            if definition is None and component_name:
                warning_var.set("Component '{}' was not found in ecmccomp.".format(component_name))
            elif component_type and component_type not in current_support_map:
                warning_var.set(
                    "Component type '{}' is not supported by EC_COMP_TYPE '{}'.".format(
                        component_type,
                        current_ec_comp_type or "<unset>",
                    )
                )
            else:
                warning_var.set("")

        def submit() -> None:
            component_name = comp_var.get().strip()
            current_ec_comp_type = ec_comp_type_var.get().strip()
            current_support_map = self.inventory.component_support.get(current_ec_comp_type, {})
            definition = self.inventory.component_definitions.get(component_name)

            if not component_name:
                messagebox.showerror("Missing component", "Select a component.", parent=dialog)
                return
            if self.inventory.component_definitions and definition is None:
                messagebox.showerror(
                    "Unknown component",
                    "Component '{}' was not found in ecmccomp.".format(component_name),
                    parent=dialog,
                )
                return
            if definition is not None and current_support_map and definition.comp_type not in current_support_map:
                messagebox.showerror(
                    "Unsupported component",
                    "Component '{}' of type '{}' is not supported by EC_COMP_TYPE '{}'.".format(
                        component_name,
                        definition.comp_type,
                        current_ec_comp_type or "<unset>",
                    ),
                    parent=dialog,
                )
                return

            macro_pairs, malformed = _parse_macro_payload(macros_var.get().strip())
            if malformed:
                messagebox.showerror(
                    "Invalid macros",
                    "Could not parse: {}".format(", ".join(malformed)),
                    parent=dialog,
                )
                return
            ch_id_value = ch_id_var.get().strip()
            parsed_ch_id = _parse_int_value(ch_id_value)
            if parsed_ch_id is None or parsed_ch_id < 1:
                messagebox.showerror(
                    "Invalid channel",
                    "CH_ID must be an integer greater than or equal to 1.",
                    parent=dialog,
                )
                return
            if definition is not None:
                support = current_support_map.get(definition.comp_type)
                allowed_macros = support.supported_macros if support is not None else set()
                invalid_macros = sorted(key for key, _value in macro_pairs if allowed_macros and key not in allowed_macros)
                if invalid_macros:
                    messagebox.showerror(
                        "Unsupported macros",
                        "These macros are not supported for {} on {}: {}".format(
                            component_name,
                            current_ec_comp_type or "<unset>",
                            ", ".join(invalid_macros),
                        ),
                        parent=dialog,
                    )
                    return
                if support is not None and support.channel_count is not None and parsed_ch_id > support.channel_count:
                    messagebox.showerror(
                        "Invalid channel",
                        "CH_ID {} is out of range for {} on {}. Allowed channels: 1..{}.".format(
                            parsed_ch_id,
                            component_name,
                            current_ec_comp_type or "<unset>",
                            support.channel_count,
                        ),
                        parent=dialog,
                    )
                    return

            items = [
                ("COMP", component_name),
                ("EC_COMP_TYPE", current_ec_comp_type),
                ("COMP_S_ID", comp_s_id_var.get().strip()),
                ("CH_ID", ch_id_var.get().strip()),
                ("MACROS", macros_var.get().strip()),
            ]
            result["command"] = _render_startup_command("applyComponent.cmd", items)
            dialog.destroy()

        def cancel() -> None:
            dialog.destroy()

        ec_comp_type_var.trace_add("write", refresh_component_context)
        comp_var.trace_add("write", refresh_component_context)
        refresh_component_context()

        button_frame = ttk.Frame(dialog)
        button_frame.grid(row=11, column=0, columnspan=2, sticky=tk.E, padx=8, pady=8)
        ttk.Button(button_frame, text="Cancel", command=cancel).pack(side=tk.RIGHT)
        ttk.Button(button_frame, text=action_label, command=submit).pack(side=tk.RIGHT, padx=(0, 6))

        dialog.columnconfigure(1, weight=1)
        dialog.bind("<Escape>", lambda _event: cancel())
        dialog.bind("<Return>", lambda _event: submit())
        dialog.deiconify()
        dialog.wait_visibility()
        dialog.grab_set()
        comp_widget.focus_set()
        self.root.wait_window(dialog)
        return result["command"]

    def _prompt_for_ecmc_command_values(self, initial_values: Dict[str, str], mode: str = "add") -> Optional[str]:
        from tkinter import messagebox

        tk = self.tk
        ttk = self.ttk
        action_label = "Edit" if mode == "edit" else "Add"

        dialog = tk.Toplevel(self.root)
        dialog.title("{} ECMC Command".format(action_label))
        dialog.transient(self.root)
        dialog.withdraw()

        syntax_values = self._available_ecmc_command_syntaxes()
        wrapper_var = tk.StringVar(value=initial_values.get("WRAPPER", "ecmcConfigOrDie").strip() or "ecmcConfigOrDie")
        command_var = tk.StringVar(value=initial_values.get("COMMAND", "").strip())
        syntax_var = tk.StringVar(value="")
        hint_var = tk.StringVar(value="")
        preview_var = tk.StringVar(value="")
        result: Dict[str, Optional[str]] = {"command": None}

        current_command = command_var.get().strip()
        matching_syntax = ""
        current_name = _extract_ecmc_inner_command_name(current_command)
        if current_name:
            definitions = self.inventory.ecmc_command_definitions.get(current_name, [])
            if definitions:
                matching_syntax = definitions[0].syntax
        if not matching_syntax and syntax_values:
            matching_syntax = syntax_values[0]
        syntax_var.set(matching_syntax)

        ttk.Label(dialog, text="Wrapper").grid(row=0, column=0, sticky=tk.W, padx=8, pady=4)
        wrapper_widget = ttk.Combobox(
            dialog,
            textvariable=wrapper_var,
            values=["ecmcConfigOrDie", "ecmcConfig"],
            width=48,
            state="readonly",
        )
        wrapper_widget.grid(row=0, column=1, sticky=tk.EW, padx=8, pady=4)

        ttk.Label(dialog, text="Syntax").grid(row=1, column=0, sticky=tk.NW, padx=8, pady=4)
        syntax_container, syntax_focus_widget = self._create_filtered_value_picker(
            dialog,
            syntax_var,
            syntax_values,
            width=48,
            height=10,
        )
        syntax_container.grid(row=1, column=1, sticky=tk.EW, padx=8, pady=4)

        ttk.Label(dialog, text="Hint").grid(row=2, column=0, sticky=tk.NW, padx=8, pady=4)
        ttk.Label(dialog, textvariable=hint_var, justify=tk.LEFT, wraplength=520).grid(
            row=2, column=1, sticky=tk.W, padx=8, pady=4
        )

        params_frame = ttk.Frame(dialog)
        params_frame.grid(row=3, column=0, columnspan=2, sticky=tk.EW, padx=8, pady=(4, 0))
        params_frame.columnconfigure(1, weight=1)
        dialog.columnconfigure(1, weight=1)

        ttk.Label(dialog, text="Preview").grid(row=4, column=0, sticky=tk.NW, padx=8, pady=4)
        ttk.Label(dialog, textvariable=preview_var, justify=tk.LEFT, wraplength=520).grid(
            row=4, column=1, sticky=tk.W, padx=8, pady=4
        )

        param_vars: List[tk.StringVar] = []
        param_refreshers: List[object] = []
        raw_arg_values = self._split_ecmc_command_arguments(current_command)

        def rebuild_preview(*_args) -> None:
            syntax = syntax_var.get().strip()
            if not syntax:
                preview_var.set(command_var.get().strip())
                return
            values = [var.get().strip() for var in param_vars]
            current_preview = self._build_ecmc_command_text(syntax, values)
            command_var.set(current_preview)
            preview_var.set(current_preview)

        def rebuild_params(*_args) -> None:
            for child in params_frame.winfo_children():
                child.destroy()
            param_vars.clear()
            param_refreshers.clear()

            syntax = syntax_var.get().strip()
            hint_var.set(self._ecmc_command_hint(syntax))
            command_name, params = self._parse_ecmc_command_signature(syntax)
            existing_args = self._split_ecmc_command_arguments(command_var.get().strip())
            if not existing_args:
                existing_args = raw_arg_values

            if not params:
                ttk.Label(
                    params_frame,
                    text="No parsed parameters for this syntax. The preview will use the selected syntax as-is.",
                    justify=tk.LEFT,
                    wraplength=520,
                ).grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=4)
                rebuild_preview()
                return

            for row, (param_type, param_name) in enumerate(params):
                ttk.Label(params_frame, text=param_name).grid(row=row, column=0, sticky=tk.W, pady=4)
                default_value = existing_args[row] if row < len(existing_args) else ""
                value_var = tk.StringVar(value=default_value)
                param_vars.append(value_var)
                dynamic_kind = self._ecmc_dynamic_param_kind(param_name)

                if dynamic_kind:
                    picker_frame = ttk.Frame(params_frame)
                    picker_frame.grid(row=row, column=1, sticky=tk.EW, pady=4)
                    picker_frame.columnconfigure(0, weight=1)
                    picker_frame.rowconfigure(1, weight=1)

                    entry_widget = ttk.Entry(picker_frame, textvariable=value_var, width=52)
                    entry_widget.grid(row=0, column=0, sticky=tk.EW)

                    list_container = ttk.Frame(picker_frame)
                    list_container.grid(row=1, column=0, sticky=tk.EW, pady=(4, 0))
                    list_container.columnconfigure(0, weight=1)
                    list_container.rowconfigure(0, weight=1)

                    listbox = tk.Listbox(
                        list_container,
                        exportselection=False,
                        height=6,
                        activestyle="none",
                    )
                    listbox.grid(row=0, column=0, sticky=tk.EW)
                    scrollbar = ttk.Scrollbar(list_container, orient=tk.VERTICAL, command=listbox.yview)
                    scrollbar.grid(row=0, column=1, sticky=tk.NS)
                    listbox.configure(yscrollcommand=scrollbar.set)

                    def refresh_dynamic_list(
                        _event=None,
                        target_var=value_var,
                        target_listbox=listbox,
                        target_kind=dynamic_kind,
                        target_index=row,
                    ) -> None:
                        current_values = [var.get().strip() for var in param_vars]
                        if target_kind == "entry_id":
                            slave_token = self._ecmc_slave_token_from_values(params, current_values)
                            base_choices = self._ecmc_entry_choices_for_slave_token(slave_token)
                            choices = self._filter_picker_values(base_choices, target_var.get().strip())
                        else:
                            choices = self._ecmc_ec_path_choices(target_var.get().strip())
                        target_listbox.delete(0, tk.END)
                        for item in choices[:200]:
                            target_listbox.insert(tk.END, item)
                        if choices:
                            target_listbox.selection_clear(0, tk.END)
                            target_listbox.selection_set(0)
                            target_listbox.activate(0)

                    def accept_dynamic_choice(
                        _event=None,
                        target_var=value_var,
                        target_listbox=listbox,
                    ) -> str:
                        selection = target_listbox.curselection()
                        if not selection:
                            return "break"
                        target_var.set(str(target_listbox.get(selection[0])))
                        return "break"

                    entry_widget.bind("<KeyRelease>", refresh_dynamic_list, add="+")
                    listbox.bind("<ButtonRelease-1>", accept_dynamic_choice, add="+")
                    listbox.bind("<Double-Button-1>", accept_dynamic_choice, add="+")
                    listbox.bind("<Return>", accept_dynamic_choice, add="+")
                    param_refreshers.append(refresh_dynamic_list)
                    refresh_dynamic_list()
                    value_var.trace_add("write", rebuild_preview)
                else:
                    choices = self._ecmc_parameter_choices(command_name, param_name, param_type)
                    if choices:
                        widget = ttk.Combobox(params_frame, textvariable=value_var, values=choices, width=48)
                        self._enable_combobox_filter(widget, choices)
                    else:
                        widget = ttk.Entry(params_frame, textvariable=value_var, width=52)
                    widget.grid(row=row, column=1, sticky=tk.EW, pady=4)
                    value_var.trace_add("write", rebuild_preview)

            for value_var in param_vars:
                value_var.trace_add("write", lambda *_args: [refresher() for refresher in param_refreshers])

            rebuild_preview()

        def submit() -> None:
            syntax = syntax_var.get().strip()
            if not syntax:
                messagebox.showerror("Missing syntax", "Select an ECMC command syntax.", parent=dialog)
                return

            _command_name, params = self._parse_ecmc_command_signature(syntax)
            values = [var.get().strip() for var in param_vars]
            if params:
                missing = [params[index][1] for index, value in enumerate(values) if not value]
                if missing:
                    messagebox.showerror(
                        "Missing parameters",
                        "Enter values for: {}".format(", ".join(missing)),
                        parent=dialog,
                    )
                    return
                command_text = self._build_ecmc_command_text(syntax, values)
            else:
                command_text = syntax
            command_text = _normalize_ecmc_command_text(command_text)

            wrapper_name = wrapper_var.get().strip() or "ecmcConfigOrDie"
            result["command"] = '{} "{}"\n'.format(wrapper_name, command_text.replace('"', '\\"'))
            dialog.destroy()

        def cancel() -> None:
            dialog.destroy()

        syntax_var.trace_add("write", rebuild_params)
        wrapper_var.trace_add("write", rebuild_preview)
        rebuild_params()

        button_frame = ttk.Frame(dialog)
        button_frame.grid(row=5, column=0, columnspan=2, sticky=tk.E, padx=8, pady=8)
        ttk.Button(button_frame, text="Cancel", command=cancel).pack(side=tk.RIGHT)
        ttk.Button(button_frame, text=action_label, command=submit).pack(side=tk.RIGHT, padx=(0, 6))

        dialog.bind("<Escape>", lambda _event: cancel())
        dialog.deiconify()
        dialog.wait_visibility()
        dialog.grab_set()
        syntax_focus_widget.focus_set()
        self.root.wait_window(dialog)
        return result["command"]

    def _ordered_value_items_for_object(self, obj: StartupObject, values: Dict[str, str]) -> List[Tuple[str, str]]:
        ordered_keys: List[str] = []
        if obj.linked_file is not None and "FILE" in values:
            ordered_keys.append("FILE")
        for key, _value in obj.details:
            if key in values and key not in ordered_keys:
                ordered_keys.append(key)
        for key, _value in obj.command_details:
            if key in values and key not in ordered_keys:
                ordered_keys.append(key)
        for key, _value in obj.linked_file_details:
            if key in values and key not in ordered_keys:
                ordered_keys.append(key)
        for key in values:
            if key not in ordered_keys:
                ordered_keys.append(key)
        return [(key, str(values.get(key, ""))) for key in ordered_keys]

    def _build_object_command_from_values(self, obj: StartupObject, values: Dict[str, str]) -> Optional[str]:
        kind = obj.kind
        ordered_items = self._ordered_value_items_for_object(obj, values)
        item_map = {key: value for key, value in ordered_items}

        if kind == "macro":
            return "epicsEnvSet({}, {})\n".format(item_map.get("NAME", "").strip(), item_map.get("VALUE", "").strip())
        if kind == "require":
            module_name = item_map.get("MODULE", "").strip()
            version = item_map.get("VERSION", "").strip()
            macro_pairs: List[Tuple[str, str]] = []
            for key, value in ordered_items:
                if key in {"MODULE", "VERSION"}:
                    continue
                if key == "ECMC_VER" and version:
                    continue
                macro_pairs.append((key, value))
            payload = ", ".join(
                "{}={}".format(key, _quote_startup_value(value))
                for key, value in macro_pairs
                if str(key).strip() and str(value).strip()
            )
            version_part = " {}".format(version) if version else ""
            payload_part = ' "{}"'.format(payload) if payload else ""
            return "require {}{}{}\n".format(module_name, version_part, payload_part)
        if kind == "ecmc_command":
            wrapper_name = item_map.get("WRAPPER", "ecmcConfigOrDie").strip() or "ecmcConfigOrDie"
            command_text = _normalize_ecmc_command_text(item_map.get("COMMAND", "").strip())
            return '{} "{}"\n'.format(wrapper_name, command_text.replace('"', '\\"'))
        if kind == "restore_record_update_rate":
            return "${SCRIPTEXEC} ${ecmccfg_DIR}restoreRecordUpdateRate.cmd\n"
        if kind in {"plcvar_analog", "plcvar_binary"}:
            script_name = "ecmcPlcAnalog.db" if kind == "plcvar_analog" else "ecmcPlcBinary.db"
            payload = ", ".join(
                "{}={}".format(key, _quote_startup_value(value))
                for key, value in ordered_items
                if str(value).strip()
            )
            return 'dbLoadRecords("{}", "{}")\n'.format(script_name, payload)

        script_name = self._module_script_name_for_object(obj)
        if not script_name:
            return None
        render_items = [(key, value) for key, value in ordered_items if key != "FILE" or str(value).strip()]
        return _render_startup_command(script_name, render_items)

    def _apply_direct_object_update(self, obj: StartupObject, values: Dict[str, str]) -> bool:
        from tkinter import messagebox

        new_line = self._build_object_command_from_values(obj, values)
        if not new_line:
            messagebox.showinfo("Unsupported update", "Direct editing is not available for this object.")
            return False
        try:
            self._rewrite_object_line(obj, new_line)
        except Exception as exc:
            messagebox.showerror("Update failed", str(exc))
            return False
        self.status_var.set("Updated {} in {}".format(obj.kind, obj.source.name))
        self._refresh_startup_tree()
        return True

    def _apply_object_update(self, obj: StartupObject, values: Dict[str, str], preferred_field: str = "") -> bool:
        from tkinter import messagebox

        new_line = self._prompt_for_object_values(
            obj.kind,
            initial_values=values,
            mode="edit",
            preferred_field=preferred_field,
        )
        if not new_line:
            return False
        try:
            self._rewrite_object_line(obj, new_line)
        except Exception as exc:
            messagebox.showerror("Update failed", str(exc))
            return False
        self.status_var.set("Edited {} in {}".format(obj.kind, obj.source.name))
        self._refresh_startup_tree()
        return True

    def _prompt_for_object_values(
        self,
        kind: str,
        initial_values: Optional[Dict[str, str]] = None,
        mode: str = "add",
        preferred_field: str = "",
    ) -> Optional[str]:
        tk = self.tk
        ttk = self.ttk
        initial_values = initial_values or {}
        action_label = "Edit" if mode == "edit" else "Add"

        if kind == "slave":
            script_file_values = self._candidate_project_files({".cmd", ".script", ".iocsh"})
            subst_values = self._candidate_project_files({".subs", ".substitutions", ".template"})
            hw_desc_values = self._available_slave_hw_descs()
            fields = [
                ("HW_DESC", "HW_DESC", initial_values.get("HW_DESC", hw_desc_values[0] if hw_desc_values else ""), "combo", hw_desc_values),
                ("SLAVE_ID", "SLAVE_ID", initial_values.get("SLAVE_ID", self._next_tree_id("slave", "SLAVE_ID")), "entry", None),
                ("SUBST_FILE", "SUBST_FILE", initial_values.get("SUBST_FILE", ""), "combo", subst_values),
                ("P_SCRIPT", "P_SCRIPT", initial_values.get("P_SCRIPT", ""), "combo", script_file_values),
                ("NELM", "NELM", initial_values.get("NELM", ""), "entry", None),
                ("DEFAULT_SUBS", "DEFAULT_SUBS", initial_values.get("DEFAULT_SUBS", ""), "entry", None),
                ("DEFAULT_SLAVE_PVS", "DEFAULT_SLAVE_PVS", initial_values.get("DEFAULT_SLAVE_PVS", ""), "entry", None),
                ("MACROS", "MACROS", initial_values.get("MACROS", ""), "entry", None),
            ]
            script_name = "addSlave.cmd"
        elif kind == "slave_config":
            slave_obj = self._context_slave_for_selected_entry()
            default_hw_desc = initial_values.get("HW_DESC", "")
            default_slave_id = initial_values.get("SLAVE_ID", "")
            if slave_obj is not None:
                slave_detail_map = dict(slave_obj.details)
                if not default_hw_desc:
                    default_hw_desc = slave_detail_map.get("HW_DESC", "")
                if not default_slave_id and slave_obj.slave_id is not None:
                    default_slave_id = str(slave_obj.slave_id)
            hw_desc_values = self._available_slave_hw_descs()
            config_values = self._available_hardware_config_values(default_hw_desc)
            fields = [
                ("CONFIG", "CONFIG", initial_values.get("CONFIG", ""), "combo", config_values),
                (
                    "LOCAL_CONFIG",
                    "LOCAL_CONFIG",
                    initial_values.get("LOCAL_CONFIG", ""),
                    "combo",
                    self._candidate_project_files({".cmd", ".script", ".iocsh"}),
                ),
                ("SLAVE_ID", "SLAVE_ID", default_slave_id, "combo", self._known_slave_ids()),
                ("HW_DESC", "HW_DESC", default_hw_desc, "combo", hw_desc_values),
                ("EXTRA_MACROS", "Extra macros", "", "entry", None),
            ]
            script_name = "applySlaveConfig.cmd"
        elif kind == "apply_config":
            fields = []
            script_name = "applyConfig.cmd"
        elif kind == "master":
            fields = [
                ("MASTER_ID", "MASTER_ID", initial_values.get("MASTER_ID", "0"), "entry", None),
            ]
            script_name = "addMaster.cmd"
        elif kind == "require":
            macro_items = []
            for key, value in initial_values.items():
                if key in {"MODULE", "VERSION"}:
                    continue
                if key == "ECMC_VER" and initial_values.get("VERSION", "").strip():
                    continue
                if str(value).strip():
                    macro_items.append("{}={}".format(key, _quote_startup_value(str(value).strip())))
            fields = [
                ("MODULE", "MODULE", initial_values.get("MODULE", "ecmccfg"), "entry", None),
                ("VERSION", "VERSION", initial_values.get("VERSION", ""), "entry", None),
                ("MACROS", "MACROS", ", ".join(macro_items), "entry", None),
            ]
            script_name = "require"
        elif kind == "axis":
            yaml_values = self._candidate_project_files({".yaml", ".yml"})
            slave_id_values = self._known_slave_ids()
            axis_id_values = self._known_axis_ids()
            fields = [
                ("FILE", "YAML file", initial_values.get("FILE", "./cfg/axis.yaml"), "combo", yaml_values),
                ("AX_NAME", "AX_NAME", initial_values.get("AX_NAME", ""), "entry", None),
                ("AXIS_ID", "AXIS_ID", initial_values.get("AXIS_ID", ""), "combo", axis_id_values),
                ("DRV_SID", "DRV_SID", initial_values.get("DRV_SID", ""), "combo", slave_id_values),
                ("ENC_SID", "ENC_SID", initial_values.get("ENC_SID", ""), "combo", slave_id_values),
                ("DRV_CH", "DRV_CH", initial_values.get("DRV_CH", ""), "entry", None),
                ("ENC_CH", "ENC_CH", initial_values.get("ENC_CH", ""), "entry", None),
                ("DEV", "DEV", initial_values.get("DEV", ""), "entry", None),
                ("PREFIX", "PREFIX", initial_values.get("PREFIX", ""), "entry", None),
                ("EXTRA_MACROS", "Extra macros", "", "entry", None),
            ]
            script_name = "loadYamlAxis.cmd"
        elif kind == "configured_axis":
            axis_config_values = self._candidate_project_files({".ax", ".pax"})
            fields = [
                ("CONFIG", "CONFIG", initial_values.get("CONFIG", "./cfg/axis.ax"), "combo", axis_config_values),
                ("DEV", "DEV", initial_values.get("DEV", ""), "entry", None),
                ("CLEAR_VARS_CMD", "CLEAR_VARS_CMD", initial_values.get("CLEAR_VARS_CMD", ""), "combo", ["", "ecmc_axis_unset", "empty"]),
                ("CFG_MACROS", "CFG_MACROS", initial_values.get("CFG_MACROS", ""), "entry", None),
            ]
            script_name = "configureAxis.cmd"
        elif kind == "macro":
            fields = [
                ("NAME", "Macro name", initial_values.get("NAME", ""), "entry", None),
                ("VALUE", "Macro value", initial_values.get("VALUE", "${ECMC_EC_SLAVE_NUM}"), "entry", None),
                (
                    "VALUE_PRESET",
                    "Preset",
                    initial_values.get("VALUE_PRESET", ""),
                    "combo",
                    ["", "Slave ID", "Master ID", "PLC ID", "Axis ID", "DataStorage ID"],
                ),
            ]
            script_name = "epicsEnvSet"
        elif kind == "encoder":
            yaml_values = self._candidate_project_files({".yaml", ".yml"})
            fields = [
                ("FILE", "YAML file", initial_values.get("FILE", "./cfg/encoder.yaml"), "combo", yaml_values),
                ("DEV", "DEV", initial_values.get("DEV", ""), "entry", None),
                ("PREFIX", "PREFIX", initial_values.get("PREFIX", ""), "entry", None),
                ("EXTRA_MACROS", "Extra macros", "", "entry", None),
            ]
            script_name = "loadYamlEnc.cmd"
        elif kind == "plc":
            plc_values = self._candidate_project_files({".plc"})
            plc_id_values = self._known_plc_ids()
            fields = [
                ("FILE", "PLC file", initial_values.get("FILE", "./cfg/main.plc"), "combo", plc_values),
                ("PLC_ID", "PLC_ID", initial_values.get("PLC_ID", self._next_tree_id("plc", "PLC_ID")), "combo", plc_id_values),
                ("SAMPLE_RATE_MS", "SAMPLE_RATE_MS", initial_values.get("SAMPLE_RATE_MS", ""), "entry", None),
                ("PLC_MACROS", "PLC_MACROS", initial_values.get("PLC_MACROS", ""), "entry", None),
                ("INC", "INC", initial_values.get("INC", ""), "entry", None),
                ("DESC", "DESC", initial_values.get("DESC", ""), "entry", None),
            ]
            script_name = "loadPLCFile.cmd"
        elif kind == "master_slave_sm":
            fields = [
                ("NAME", "NAME", initial_values.get("NAME", ""), "entry", None),
                ("MST_GRP_NAME", "MST_GRP_NAME", initial_values.get("MST_GRP_NAME", ""), "entry", None),
                ("SLV_GRP_NAME", "SLV_GRP_NAME", initial_values.get("SLV_GRP_NAME", ""), "entry", None),
                ("MST_DISABLE", "MST_DISABLE", initial_values.get("MST_DISABLE", "0"), "combo", ["0", "1"]),
                ("SLV_DISABLE", "SLV_DISABLE", initial_values.get("SLV_DISABLE", "0"), "combo", ["0", "1"]),
                ("SM_ID", "SM_ID", initial_values.get("SM_ID", ""), "entry", None),
            ]
            script_name = "addMasterSlaveSM.cmd"
        elif kind == "subst_config":
            subst_values = self._candidate_project_files({".subs", ".subst", ".substitutions", ".template"})
            fields = [
                ("FILE", "Subst file", initial_values.get("FILE", "./cfg.subs"), "combo", subst_values),
                ("MACROS", "MACROS", initial_values.get("MACROS", ""), "entry", None),
            ]
            script_name = "loadSubstConfig.cmd"
        elif kind == "component":
            return self._prompt_for_component_values(initial_values, mode=mode)
        elif kind == "plugin":
            plugin_values = self._candidate_project_files({".so", ".dylib", ".dll"})
            fields = [
                ("FILE", "Plugin file", initial_values.get("FILE", "./ecmcPlugin.so"), "combo", plugin_values),
                ("PLUGIN_ID", "PLUGIN_ID", initial_values.get("PLUGIN_ID", self._next_tree_id("plugin", "PLUGIN_ID")), "entry", None),
                ("CONFIG", "CONFIG", initial_values.get("CONFIG", ""), "entry", None),
                ("REPORT", "REPORT", initial_values.get("REPORT", ""), "entry", None),
            ]
            script_name = "loadPlugin.cmd"
        elif kind == "datastorage":
            fields = [
                ("DS_SIZE", "DS_SIZE", initial_values.get("DS_SIZE", "1000"), "entry", None),
                ("DS_ID", "DS_ID", initial_values.get("DS_ID", self._next_tree_id("datastorage", "DS_ID")), "entry", None),
                ("DS_TYPE", "DS_TYPE", initial_values.get("DS_TYPE", ""), "entry", None),
                ("SAMPLE_RATE_MS", "SAMPLE_RATE_MS", initial_values.get("SAMPLE_RATE_MS", ""), "entry", None),
                ("DS_DEBUG", "DS_DEBUG", initial_values.get("DS_DEBUG", ""), "entry", None),
                ("DESC", "DESC", initial_values.get("DESC", ""), "entry", None),
            ]
            script_name = "addDataStorage.cmd"
        elif kind == "ecsdo":
            slave_id_values = self._known_slave_ids()
            default_slave_id = ""
            entry = self._selected_startup_entry()
            if entry is not None:
                entry_type, payload = entry
                if entry_type != "file":
                    default_slave_id = str(payload.slave_id or payload.parent_slave_id or "")
            fields = [
                ("SLAVE_ID", "SLAVE_ID", initial_values.get("SLAVE_ID", default_slave_id), "combo", slave_id_values),
                ("INDEX", "INDEX", initial_values.get("INDEX", "0x0000"), "entry", None),
                ("SUBINDEX", "SUBINDEX", initial_values.get("SUBINDEX", "0x00"), "entry", None),
                ("DT", "DT", initial_values.get("DT", "U16"), "combo", ["BIT", "U8", "S8", "U16", "S16", "U32", "S32", "U64", "S64", "F32", "F64"]),
                ("NAME", "NAME", initial_values.get("NAME", ""), "entry", None),
                ("P_SCRIPT", "P_SCRIPT", initial_values.get("P_SCRIPT", ""), "combo", self._candidate_project_files({".cmd", ".script", ".iocsh"})),
            ]
            script_name = "addEcSdoRT.cmd"
        elif kind == "ecdataitem":
            slave_id_values = self._known_slave_ids()
            default_slave_id = ""
            entry = self._selected_startup_entry()
            if entry is not None:
                entry_type, payload = entry
                if entry_type != "file":
                    default_slave_id = str(payload.slave_id or payload.parent_slave_id or "")
            fields = [
                ("STRT_ENTRY_S_ID", "STRT_ENTRY_S_ID", initial_values.get("STRT_ENTRY_S_ID", default_slave_id), "combo", slave_id_values),
                ("STRT_ENTRY_NAME", "STRT_ENTRY_NAME", initial_values.get("STRT_ENTRY_NAME", ""), "entry", None),
                ("OFFSET_BYTE", "OFFSET_BYTE", initial_values.get("OFFSET_BYTE", ""), "entry", None),
                ("OFFSET_BITS", "OFFSET_BITS", initial_values.get("OFFSET_BITS", ""), "entry", None),
                ("RW", "RW", initial_values.get("RW", "2"), "combo", ["0", "1", "2"]),
                ("DT", "DT", initial_values.get("DT", "U16"), "combo", ["BIT", "U8", "S8", "U16", "S16", "U32", "S32", "U64", "S64", "F32", "F64"]),
                ("NAME", "NAME", initial_values.get("NAME", ""), "entry", None),
                ("P_SCRIPT", "P_SCRIPT", initial_values.get("P_SCRIPT", ""), "combo", self._candidate_project_files({".cmd", ".script", ".iocsh"})),
                ("REC_FIELDS", "REC_FIELDS", initial_values.get("REC_FIELDS", ""), "entry", None),
                ("REC_TYPE", "REC_TYPE", initial_values.get("REC_TYPE", ""), "combo", ["ai", "ao", "bi", "bo", "longin", "longout", "mbbi", "mbbo", "stringin", "stringout", "waveform"]),
                ("INIT_VAL", "INIT_VAL", initial_values.get("INIT_VAL", ""), "entry", None),
                ("LOAD_RECS", "LOAD_RECS", initial_values.get("LOAD_RECS", ""), "entry", None),
            ]
            script_name = "addEcDataItem.cmd"
        elif kind == "pvt_controller":
            fields = [
                ("TRG_EC_ENTRY", "TRG_EC_ENTRY", initial_values.get("TRG_EC_ENTRY", ""), "combo", self._ecmc_ec_path_choices("")),
                ("TRG_DUR_S", "TRG_DUR_S", initial_values.get("TRG_DUR_S", "0.1"), "entry", None),
                ("NAXES", "NAXES", initial_values.get("NAXES", ""), "entry", None),
                ("NPOINTS", "NPOINTS", initial_values.get("NPOINTS", ""), "entry", None),
                ("NREADBACK", "NREADBACK", initial_values.get("NREADBACK", ""), "entry", None),
                ("NPULSES", "NPULSES", initial_values.get("NPULSES", ""), "entry", None),
                ("MAX_SIZE", "MAX_SIZE", initial_values.get("MAX_SIZE", ""), "entry", None),
                ("SOFT_TRG_FLNK", "SOFT_TRG_FLNK", initial_values.get("SOFT_TRG_FLNK", ""), "entry", None),
            ]
            script_name = "pvtControllerConfig.cmd"
        elif kind == "lut":
            lut_values = self._candidate_project_files({".lut", ".corr", ".txt"})
            fields = [
                ("FILE", "LUT file", initial_values.get("FILE", "./cfg/lut.txt"), "combo", lut_values),
                ("LUT_ID", "LUT_ID", initial_values.get("LUT_ID", self._next_tree_id("lut", "LUT_ID")), "entry", None),
            ]
            script_name = "loadLUTFile.cmd"
        elif kind in {"plcvar_analog", "plcvar_binary"}:
            plc_id_values = self._known_plc_ids()
            default_plc_id = ""
            entry = self._selected_startup_entry()
            if entry is not None:
                entry_type, payload = entry
                if entry_type != "file":
                    if payload.kind == "plc":
                        for key, value in payload.details:
                            if key == "PLC_ID":
                                default_plc_id = value
                                break
                    elif payload.parent_plc_id is not None:
                        default_plc_id = str(payload.parent_plc_id)
            fields = [
                ("P", "P", initial_values.get("P", "$(IOC):"), "entry", None),
                ("PORT", "PORT", initial_values.get("PORT", "MC_CPU1"), "entry", None),
                (
                    "ASYN_NAME",
                    "ASYN_NAME",
                    initial_values.get("ASYN_NAME", "plcs.plc{}.static.var".format(default_plc_id or "0")),
                    "combo",
                    ["plcs.plc{}.static.var".format(plc_id) for plc_id in plc_id_values] if plc_id_values else [],
                ),
                ("REC_NAME", "REC_NAME", initial_values.get("REC_NAME", "-Var"), "entry", None),
                ("TSE", "TSE", initial_values.get("TSE", "0"), "combo", ["0", "1", "2", "-2"]),
                ("T_SMP_MS", "T_SMP_MS", initial_values.get("T_SMP_MS", "1000"), "entry", None),
                ("EXTRA_MACROS", "Extra macros", "", "entry", None),
            ]
            script_name = "ecmcPlcAnalog.db" if kind == "plcvar_analog" else "ecmcPlcBinary.db"
        elif kind == "ecmc_command":
            return self._prompt_for_ecmc_command_values(initial_values, mode=mode)
        elif kind == "record_update_rate":
            fields = [
                ("RATE_MS", "RATE_MS", initial_values.get("RATE_MS", ""), "entry", None),
            ]
            script_name = "setRecordUpdateRate.cmd"
        elif kind == "restore_record_update_rate":
            fields = []
            script_name = "restoreRecordUpdateRate.cmd"
        else:
            return None

        dialog = tk.Toplevel(self.root)
        dialog.title("{} {}".format(action_label, kind.title()))
        dialog.transient(self.root)
        dialog.withdraw()

        vars_by_name = {}
        first_widget = [None]
        preferred_focus_widget = [None]
        result = {"command": None}
        ecmc_command_hint_var = tk.StringVar(value="")

        for row, (name, label, default, widget_kind, values) in enumerate(fields):
            ttk.Label(dialog, text=label).grid(row=row, column=0, sticky=tk.W, padx=8, pady=4)
            var = tk.StringVar(value=default)
            vars_by_name[name] = var
            if kind in {"slave", "slave_config"} and name == "HW_DESC" and values:
                container, focus_widget = self._create_filtered_value_picker(dialog, var, list(values or []), width=48)
                container.grid(row=row, column=1, sticky=tk.EW, padx=8, pady=4)
                widget = focus_widget
                dialog.rowconfigure(row, weight=1)
            elif widget_kind == "combo":
                if kind == "ecmc_command" and name == "COMMAND" and values:
                    container, focus_widget = self._create_filtered_value_picker(dialog, var, list(values or []), width=48, height=10)
                    container.grid(row=row, column=1, sticky=tk.EW, padx=8, pady=4)
                    widget = focus_widget
                    dialog.rowconfigure(row, weight=1)
                else:
                    widget = ttk.Combobox(dialog, textvariable=var, values=values or [], width=48)
                    if values:
                        self._enable_combobox_filter(
                            widget,
                            list(values or []),
                            auto_post=(kind in {"slave", "slave_config"} and name == "HW_DESC"),
                        )
            else:
                widget = ttk.Entry(dialog, textvariable=var, width=52)
            if not (kind == "ecmc_command" and name == "COMMAND" and values):
                widget.grid(row=row, column=1, sticky=tk.EW, padx=8, pady=4)
            if first_widget[0] is None:
                first_widget[0] = widget
            if preferred_field and name == preferred_field:
                preferred_focus_widget[0] = widget

        next_row = len(fields)
        if kind == "ecmc_command":
            ttk.Label(dialog, text="Hint").grid(row=next_row, column=0, sticky=tk.NW, padx=8, pady=4)
            ttk.Label(dialog, textvariable=ecmc_command_hint_var, justify=tk.LEFT, wraplength=460).grid(
                row=next_row, column=1, sticky=tk.W, padx=8, pady=4
            )
            next_row += 1

            def refresh_ecmc_command_hint(*_args) -> None:
                ecmc_command_hint_var.set(self._ecmc_command_hint(vars_by_name["COMMAND"].get().strip()))

            vars_by_name["COMMAND"].trace_add("write", refresh_ecmc_command_hint)
            refresh_ecmc_command_hint()
        elif kind == "restore_record_update_rate":
            ttk.Label(
                dialog,
                text="Restores record update rate to the original startup setting.",
                justify=tk.LEFT,
                wraplength=460,
            ).grid(row=next_row, column=0, columnspan=2, sticky=tk.W, padx=8, pady=4)
            next_row += 1
        elif kind == "apply_config":
            ttk.Label(
                dialog,
                text="Applies the EtherCAT bus configuration and calculates process image offsets.",
                justify=tk.LEFT,
                wraplength=460,
            ).grid(row=next_row, column=0, columnspan=2, sticky=tk.W, padx=8, pady=4)
            next_row += 1

        if kind == "macro":
            def apply_macro_preset(*_args):
                preset = vars_by_name["VALUE_PRESET"].get().strip()
                preset_map = {
                    "Slave ID": "${ECMC_EC_SLAVE_NUM}",
                    "Master ID": "${ECMC_EC_MASTER_ID}",
                    "PLC ID": "${ECMC_PLC_ID}",
                    "Axis ID": "${AX_ID}",
                    "DataStorage ID": "${DS_ID}",
                }
                if preset in preset_map:
                    vars_by_name["VALUE"].set(preset_map[preset])

            vars_by_name["VALUE_PRESET"].trace_add("write", apply_macro_preset)

        def submit():
            items = []
            extra_macros = ""
            for name, _label, _default, _widget_kind, _values in fields:
                value = vars_by_name[name].get().strip()
                if name == "EXTRA_MACROS":
                    extra_macros = value
                    continue
                if kind == "macro" and name == "VALUE_PRESET":
                    continue
                items.append((name, value))
            items.extend(_parse_extra_macro_items(extra_macros))
            if kind == "macro":
                name = ""
                value = ""
                for key, item_value in items:
                    if key == "NAME":
                        name = item_value
                    elif key == "VALUE":
                        value = item_value
                result["command"] = "epicsEnvSet({}, {})\n".format(name, value)
            elif kind == "require":
                item_map = {key: value for key, value in items}
                module_name = item_map.get("MODULE", "").strip()
                version = item_map.get("VERSION", "").strip()
                macro_pairs, malformed = _parse_macro_payload(item_map.get("MACROS", ""))
                if malformed:
                    from tkinter import messagebox

                    messagebox.showerror(
                        "Invalid macros",
                        "Could not parse: {}".format(", ".join(malformed)),
                        parent=dialog,
                    )
                    return
                if version:
                    macro_pairs = [(key, value) for key, value in macro_pairs if key != "ECMC_VER"]
                payload = ", ".join(
                    "{}={}".format(key, _quote_startup_value(value))
                    for key, value in macro_pairs
                    if str(key).strip()
                )
                version_part = " {}".format(version) if version else ""
                payload_part = ' "{}"'.format(payload) if payload else ""
                result["command"] = "require {}{}{}\n".format(module_name, version_part, payload_part)
            elif kind == "ecmc_command":
                item_map = {key: value for key, value in items}
                wrapper_name = item_map.get("WRAPPER", "ecmcConfigOrDie").strip() or "ecmcConfigOrDie"
                command_text = item_map.get("COMMAND", "").strip()
                if not command_text:
                    from tkinter import messagebox

                    messagebox.showerror("Missing command", "Enter an ECMC command string.", parent=dialog)
                    return
                result["command"] = '{} "{}"\n'.format(wrapper_name, command_text.replace('"', '\\"'))
            elif kind == "restore_record_update_rate":
                result["command"] = '${SCRIPTEXEC} ${ecmccfg_DIR}%s\n' % script_name
            elif kind in {"plcvar_analog", "plcvar_binary"}:
                payload = ", ".join(
                    "{}={}".format(key, _quote_startup_value(value))
                    for key, value in items
                    if str(value).strip()
                )
                result["command"] = 'dbLoadRecords("{}", "{}")\n'.format(script_name, payload)
            else:
                result["command"] = _render_startup_command(script_name, items)
            dialog.destroy()

        def cancel():
            dialog.destroy()

        button_frame = ttk.Frame(dialog)
        button_frame.grid(row=next_row, column=0, columnspan=2, sticky=tk.E, padx=8, pady=8)
        ttk.Button(button_frame, text="Cancel", command=cancel).pack(side=tk.RIGHT)
        ttk.Button(button_frame, text=action_label, command=submit).pack(side=tk.RIGHT, padx=(0, 6))

        dialog.columnconfigure(1, weight=1)
        dialog.bind("<Escape>", lambda _event: cancel())
        dialog.bind("<Return>", lambda _event: submit())
        dialog.deiconify()
        dialog.wait_visibility()
        dialog.grab_set()
        focus_widget = preferred_focus_widget[0] or first_widget[0]
        if focus_widget is not None:
            focus_widget.focus_set()
            if hasattr(focus_widget, "selection_range"):
                try:
                    focus_widget.selection_range(0, "end")
                except Exception:
                    pass
        self.root.wait_window(dialog)
        return result["command"]

    def _rewrite_object_line(self, obj: StartupObject, new_line: str) -> None:
        resolved_target = obj.source.resolve()
        self._remember_current_buffer()
        if resolved_target in self.file_buffers:
            content = self.file_buffers[resolved_target]
        elif resolved_target.exists():
            content = _read_text(resolved_target)
        else:
            raise IOError("Missing file: {}".format(resolved_target))

        lines = content.splitlines(True)
        index = obj.line - 1
        if index < 0 or index >= len(lines):
            raise IndexError("Line {} out of range in {}".format(obj.line, resolved_target))
        lines[index] = new_line
        new_content = "".join(lines)
        self.file_buffers[resolved_target] = new_content
        resolved_target.write_text(new_content, encoding="utf-8")

        if self.current_edit_path == resolved_target:
            self.editor_text.delete("1.0", "end")
            self.editor_text.insert("1.0", new_content)
            self._highlight_editor_line(obj.line)

    def _default_new_object_file(self, startup_file: Path, kind: str) -> Path:
        startup_dir = startup_file.resolve().parent
        cfg_dir = startup_dir / "cfg"
        target_dir = cfg_dir if cfg_dir.exists() else startup_dir
        filename_map = {
            "axis": "axis.yaml",
            "encoder": "encoder.yaml",
            "plc": "main.plc",
        }
        return target_dir / filename_map[kind]

    def _extract_object_file_target(self, kind: str, command_text: str, startup_file: Path) -> Optional[Path]:
        if kind not in {"axis", "encoder", "plc"}:
            return None
        payload = _extract_script_call_macro_text(command_text.strip())
        pairs, _malformed = _parse_macro_payload(payload)
        file_value = ""
        for key, value in pairs:
            if key.upper() == "FILE":
                file_value = _strip_quotes(value).strip()
                break
        if not file_value:
            return self._default_new_object_file(startup_file, kind)
        if file_value.startswith("./cfg/") and not (startup_file.resolve().parent / "cfg").exists():
            return self._default_new_object_file(startup_file, kind).with_name(Path(file_value).name)
        candidate = Path(file_value)
        if candidate.is_absolute():
            return candidate
        return (startup_file.resolve().parent / candidate).resolve()

    def _starter_file_content(self, kind: str) -> str:
        return starter_file_content(kind)

    def _ensure_object_file_exists(self, kind: str, command_text: str, startup_file: Path) -> Optional[Path]:
        file_target = self._extract_object_file_target(kind, command_text, startup_file)
        if file_target is None:
            return None
        file_target.parent.mkdir(parents=True, exist_ok=True)
        if not file_target.exists():
            file_target.write_text(self._starter_file_content(kind), encoding="utf-8")
        return file_target

    def _is_top_level_object_kind(self, kind: str) -> bool:
        return kind not in {"component", "encoder", "plcvar_analog", "plcvar_binary"}

    def _prepare_insert_block(
        self,
        lines: List[str],
        insert_at: int,
        block_text: str,
        top_level: bool,
    ) -> Tuple[str, int]:
        block = block_text.rstrip("\n") + "\n"
        prefix = ""
        suffix = ""

        if top_level:
            if insert_at > 0 and lines[insert_at - 1].strip():
                prefix = "\n"
            if insert_at < len(lines) and lines[insert_at].strip():
                suffix = "\n"

        return prefix + block + suffix, insert_at + 1 + (1 if prefix else 0)

    def _insert_object_template(self, kind: str, before_selected: bool = False) -> None:
        from tkinter import messagebox

        entry = self._selected_startup_entry()
        if entry is None:
            if not self.startup_var.get().strip():
                if not self._new_startup():
                    return
            startup_path = Path(self.startup_var.get().strip()).expanduser().resolve()
            entry = ("file", StartupFileNode(startup_path, None, 0))

        selected_kind = self._selected_object_kind()
        if kind == "component" and selected_kind != "slave":
            messagebox.showinfo("Invalid selection", "Select a slave object before adding a component.")
            return
        if kind == "encoder" and selected_kind != "axis":
            messagebox.showinfo("Invalid selection", "Select an axis object before adding an encoder.")
            return
        if kind in {"plcvar_analog", "plcvar_binary"} and selected_kind != "plc":
            messagebox.showinfo("Invalid selection", "Select a PLC object before adding a PLC variable.")
            return

        entry_type, payload = entry
        if entry_type == "file":
            target_path = payload.path
            target_line = None if not before_selected else 1
        else:
            obj = payload
            target_path = obj.source
            if kind in {"component", "encoder", "plcvar_analog", "plcvar_binary"}:
                target_line = obj.line
                before_selected = False
            else:
                target_line = obj.line

        resolved_target = target_path.resolve()
        self._remember_current_buffer()
        if resolved_target in self.file_buffers:
            content = self.file_buffers[resolved_target]
        elif resolved_target.exists():
            content = _read_text(resolved_target)
        else:
            messagebox.showerror("File missing", "Cannot update missing file:\n{}".format(resolved_target))
            return

        initial_values: Dict[str, str] = {}
        if kind == "slave":
            lines = content.splitlines(True)
            if target_line is None:
                insert_at = len(lines)
            else:
                insert_at = max(0, min(len(lines), target_line - 1 + (0 if before_selected else 1)))
            initial_values["SLAVE_ID"] = self._default_insert_slave_id(resolved_target, content, insert_at + 1)

        insert_text = self._prompt_for_object_values(kind, initial_values=initial_values)
        if not insert_text:
            return

        created_file = self._ensure_object_file_exists(kind, insert_text, resolved_target)

        lines = content.splitlines(True)
        if target_line is None:
            insert_at = len(lines)
        else:
            insert_at = max(0, min(len(lines), target_line - 1 + (0 if before_selected else 1)))
        insert_block, highlight_line = self._prepare_insert_block(
            lines,
            insert_at,
            insert_text,
            self._is_top_level_object_kind(kind),
        )
        lines.insert(insert_at, insert_block)
        new_content = "".join(lines)
        self.file_buffers[resolved_target] = new_content
        resolved_target.write_text(new_content, encoding="utf-8")

        if self.current_edit_path == resolved_target:
            self.editor_text.delete("1.0", "end")
            self.editor_text.insert("1.0", new_content)
            self._highlight_editor_line(highlight_line)

        if created_file is not None:
            self.status_var.set("Inserted {} in {} and created {}".format(kind, resolved_target.name, created_file.name))
        else:
            self.status_var.set("Inserted {} in {}".format(kind, resolved_target.name))
        self._refresh_startup_tree()

    def _collect_subtree_objects(self, item_id: str) -> List[StartupObject]:
        objects = []
        entry = self.startup_item_map.get(item_id)
        if entry is not None and entry[0] == "object":
            objects.append(entry[1])
        for child_id in self.startup_tree.get_children(item_id):
            objects.extend(self._collect_subtree_objects(child_id))
        return objects

    def _selected_object_item(self) -> Optional[Tuple[str, StartupObject]]:
        selected = self.startup_tree.selection()
        if not selected:
            return None
        entry = self.startup_item_map.get(selected[0])
        if entry is None or not isinstance(entry[1], StartupObject):
            return None
        obj = entry[1]
        object_item = selected[0]
        if entry[0] != "object":
            object_item = self.object_tree_items.get(self._object_tree_key(obj), object_item)
        return object_item, obj

    def _selected_object_items(self) -> List[Tuple[str, StartupObject]]:
        selected_items: List[Tuple[str, StartupObject]] = []
        seen_items: Set[str] = set()
        for item_id in self.startup_tree.selection():
            entry = self.startup_item_map.get(item_id)
            if entry is None or not isinstance(entry[1], StartupObject):
                continue
            obj = entry[1]
            object_item = item_id
            if entry[0] != "object":
                object_item = self.object_tree_items.get(self._object_tree_key(obj), object_item)
            if object_item in seen_items:
                continue
            seen_items.add(object_item)
            selected_items.append((object_item, obj))
        return selected_items

    def _can_move_selected_object(self, direction: int) -> bool:
        selected_info = self._selected_object_item()
        if selected_info is None:
            return False
        object_item, _obj = selected_info
        parent_item = self.startup_tree.parent(object_item)
        sibling_items = [
            item_id
            for item_id in self.startup_tree.get_children(parent_item)
            if self.startup_item_map.get(item_id, ("", None))[0] == "object"
        ]
        if object_item not in sibling_items:
            return False
        index = sibling_items.index(object_item)
        neighbor_index = index + direction
        return 0 <= neighbor_index < len(sibling_items)

    def _move_selected_object(self, direction: int) -> None:
        from tkinter import messagebox

        selected_info = self._selected_object_item()
        if selected_info is None:
            messagebox.showinfo("No selection", "Select an object first.")
            return

        object_item, obj = selected_info
        parent_item = self.startup_tree.parent(object_item)
        sibling_items = [
            item_id
            for item_id in self.startup_tree.get_children(parent_item)
            if self.startup_item_map.get(item_id, ("", None))[0] == "object"
        ]
        if object_item not in sibling_items:
            return
        current_index = sibling_items.index(object_item)
        neighbor_index = current_index + direction
        if neighbor_index < 0 or neighbor_index >= len(sibling_items):
            return

        neighbor_item = sibling_items[neighbor_index]
        neighbor_entry = self.startup_item_map.get(neighbor_item)
        if neighbor_entry is None or neighbor_entry[0] != "object":
            return
        neighbor_obj = neighbor_entry[1]

        current_objects = self._collect_subtree_objects(object_item)
        neighbor_objects = self._collect_subtree_objects(neighbor_item)
        current_path = obj.source.resolve()
        neighbor_path = neighbor_obj.source.resolve()
        if current_path != neighbor_path:
            messagebox.showinfo("Move unsupported", "Objects can only be moved within the same file.")
            return

        current_lines = sorted(item.line for item in current_objects)
        neighbor_lines = sorted(item.line for item in neighbor_objects)
        if not current_lines or not neighbor_lines:
            return

        self._remember_current_buffer()
        if current_path in self.file_buffers:
            content = self.file_buffers[current_path]
        elif current_path.exists():
            content = _read_text(current_path)
        else:
            messagebox.showerror("File missing", "Cannot move object in missing file:\n{}".format(current_path))
            return

        lines = content.splitlines(True)
        current_start = min(current_lines) - 1
        current_end = max(current_lines)
        neighbor_start = min(neighbor_lines) - 1
        neighbor_end = max(neighbor_lines)

        if direction < 0:
            move_block = lines[current_start:current_end]
            neighbor_block = lines[neighbor_start:neighbor_end]
            middle_block = lines[neighbor_end:current_start]
            new_lines = lines[:neighbor_start] + move_block + middle_block + neighbor_block + lines[current_end:]
        else:
            move_block = lines[current_start:current_end]
            neighbor_block = lines[neighbor_start:neighbor_end]
            middle_block = lines[current_end:neighbor_start]
            new_lines = lines[:current_start] + neighbor_block + middle_block + move_block + lines[neighbor_end:]

        new_content = "".join(new_lines)
        self.file_buffers[current_path] = new_content
        current_path.write_text(new_content, encoding="utf-8")

        if self.current_edit_path == current_path:
            self.editor_text.delete("1.0", "end")
            self.editor_text.insert("1.0", new_content)

        self.status_var.set("Moved {} {}".format(obj.kind, "up" if direction < 0 else "down"))
        self._refresh_startup_tree()

    def _move_selected_object_up(self) -> None:
        self._move_selected_object(-1)

    def _move_selected_object_down(self) -> None:
        self._move_selected_object(1)

    def _macro_assignment_for_copy(self, key: str, value: str) -> str:
        cleaned_key = str(key).strip()
        cleaned_value = str(value)
        quoted_value = _quote_startup_value(cleaned_value)
        if cleaned_value == "" and quoted_value == "":
            quoted_value = "''"
        return "{}={}".format(cleaned_key, quoted_value)

    def _macro_sections_for_object(self, obj: StartupObject) -> List[Tuple[str, List[Tuple[str, str]]]]:
        sections: List[Tuple[str, List[Tuple[str, str]]]] = []
        if obj.kind == "macro":
            detail_map = dict(obj.details)
            macro_name = detail_map.get("NAME", "").strip()
            macro_value = detail_map.get("VALUE", "")
            if macro_name:
                sections.append(("macro", [(macro_name, macro_value)]))
            return sections

        command_macros = list(self._current_object_macro_map(obj).items())
        if command_macros:
            sections.append(("command", command_macros))
        if obj.linked_file_details:
            sections.append(("linked", list(obj.linked_file_details)))
        return sections

    def _selected_object_subtree_macro_text(self) -> Optional[Tuple[int, str]]:
        from tkinter import messagebox

        selected_info = self._selected_object_items()
        if not selected_info:
            messagebox.showinfo("Invalid selection", "Select one or more object nodes to copy macros.")
            return None

        all_subtree_objects: List[StartupObject] = []
        seen_keys: Set[Tuple[Path, int, str, str]] = set()
        for root_item, _root_obj in selected_info:
            for obj in self._collect_subtree_objects(root_item):
                object_key = self._object_tree_key(obj)
                if object_key in seen_keys:
                    continue
                seen_keys.add(object_key)
                all_subtree_objects.append(obj)

        rendered_lines: List[str] = []
        section_count = 0
        single_object = len(all_subtree_objects) == 1
        for obj in sorted(all_subtree_objects, key=lambda item: (str(item.source), item.line, item.title)):
            sections = self._macro_sections_for_object(obj)
            for scope_name, pairs in sections:
                rendered_pairs = [
                    self._macro_assignment_for_copy(key, value)
                    for key, value in pairs
                    if str(key).strip()
                ]
                if not rendered_pairs:
                    continue
                if single_object and len(sections) == 1:
                    rendered_lines.append(", ".join(rendered_pairs))
                else:
                    rendered_lines.append("{} | {}: {}".format(obj.title, scope_name, ", ".join(rendered_pairs)))
                section_count += 1

        if not rendered_lines:
            messagebox.showinfo("No macros", "The selected object subtree does not contain any macros to copy.")
            return None

        return section_count, "\n".join(rendered_lines)

    def _copy_selected_macros(self) -> None:
        copied = self._selected_object_subtree_macro_text()
        if copied is None:
            return
        section_count, text = copied
        self._copy_text_to_clipboard(text)
        self.status_var.set("Copied {} macro section(s)".format(section_count))

    def _selected_object_subtree_text(self) -> Optional[Tuple[List[StartupObject], str]]:
        from tkinter import messagebox

        selected_info = self._selected_object_items()
        if not selected_info:
            messagebox.showinfo("Invalid selection", "Select one or more object nodes to copy.")
            return None

        all_subtree_objects: List[StartupObject] = []
        seen_keys: Set[Tuple[Path, int, str, str]] = set()
        source_path: Optional[Path] = None
        root_objects: List[StartupObject] = []
        for root_item, root_obj in selected_info:
            root_objects.append(root_obj)
            subtree_objects = self._collect_subtree_objects(root_item)
            if not subtree_objects:
                continue
            current_source_path = root_obj.source.resolve()
            if source_path is None:
                source_path = current_source_path
            elif current_source_path != source_path:
                messagebox.showinfo("Copy unsupported", "Only objects from one startup file can be copied together.")
                return None
            for obj in subtree_objects:
                object_key = self._object_tree_key(obj)
                if object_key in seen_keys:
                    continue
                seen_keys.add(object_key)
                all_subtree_objects.append(obj)

        if source_path is None or not all_subtree_objects:
            return None

        if source_path in self.file_buffers:
            content = self.file_buffers[source_path]
        elif source_path.exists():
            content = _read_text(source_path)
        else:
            messagebox.showerror("File missing", "Cannot copy from missing file:\n{}".format(source_path))
            return None

        lines = content.splitlines(True)
        line_numbers = sorted(obj.line for obj in all_subtree_objects)
        block_lines = [lines[line_no - 1] for line_no in line_numbers if 0 < line_no <= len(lines)]
        root_objects.sort(key=lambda item: item.line)
        return root_objects, "".join(block_lines)

    def _copy_selected_object(self) -> None:
        copied = self._selected_object_subtree_text()
        if copied is None:
            return
        objects, text = copied
        self.copied_object_text = text
        self.copied_object_kind = objects[0].kind if len(objects) == 1 else "objects"
        self.copied_object_top_level = any(self._is_top_level_object_kind(obj.kind) for obj in objects)
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        except Exception:
            pass
        self.status_var.set(
            "Copied {} {}".format(len(objects), "object" if len(objects) == 1 else "objects")
        )
        self._refresh_context_panel()

    def _on_tree_copy(self, _event=None) -> str:
        self._copy_selected_object()
        return "break"

    def _paste_copied_object(self) -> None:
        from tkinter import messagebox

        if not self.copied_object_text.strip():
            messagebox.showinfo("Nothing copied", "Copy an object first.")
            return

        entry = self._selected_startup_entry()
        if entry is None:
            messagebox.showinfo("No selection", "Select a file or object where the copy should be pasted.")
            return

        entry_type, payload = entry
        if entry_type == "file":
            target_path = payload.path.resolve()
            insert_line = None
        elif entry_type == "object":
            target_path = payload.source.resolve()
            subtree_objects = self._collect_subtree_objects(self.startup_tree.selection()[0])
            insert_line = max(obj.line for obj in subtree_objects) if subtree_objects else payload.line
        else:
            messagebox.showinfo("Invalid selection", "Select a file or object node to paste into.")
            return

        self._remember_current_buffer()
        if target_path in self.file_buffers:
            content = self.file_buffers[target_path]
        elif target_path.exists():
            content = _read_text(target_path)
        else:
            messagebox.showerror("File missing", "Cannot paste into missing file:\n{}".format(target_path))
            return

        lines = content.splitlines(True)
        insert_at = len(lines) if insert_line is None else max(0, min(len(lines), insert_line))
        block_text, highlight_line = self._prepare_insert_block(
            lines,
            insert_at,
            self.copied_object_text,
            self.copied_object_top_level,
        )
        lines.insert(insert_at, block_text)
        new_content = "".join(lines)
        self.file_buffers[target_path] = new_content
        target_path.write_text(new_content, encoding="utf-8")

        if self.current_edit_path == target_path:
            self.editor_text.delete("1.0", "end")
            self.editor_text.insert("1.0", new_content)
            self._highlight_editor_line(highlight_line)

        self.status_var.set("Pasted {} into {}".format(self.copied_object_kind or "object", target_path.name))
        self._refresh_startup_tree()

    def _on_tree_paste(self, _event=None) -> str:
        self._paste_copied_object()
        return "break"

    def _remove_selected_object(self) -> None:
        from tkinter import messagebox

        selected = self.startup_tree.selection()
        if not selected:
            messagebox.showinfo("No selection", "Select one or more objects first.")
            return

        selected_info = self._selected_object_items()
        if not selected_info:
            messagebox.showinfo("Invalid selection", "Select one or more object nodes to remove.")
            return

        subtree_objects: List[StartupObject] = []
        seen_keys: Set[Tuple[Path, int, str, str]] = set()
        for object_item, _obj in selected_info:
            for subtree_obj in self._collect_subtree_objects(object_item):
                object_key = self._object_tree_key(subtree_obj)
                if object_key in seen_keys:
                    continue
                seen_keys.add(object_key)
                subtree_objects.append(subtree_obj)

        lines_by_path = {}
        for obj in subtree_objects:
            lines_by_path.setdefault(obj.source.resolve(), set()).add(obj.line)

        summary = []
        for path, lines in sorted(lines_by_path.items(), key=lambda item: str(item[0])):
            summary.append("{}: line(s) {}".format(self._relative_display(path), ", ".join(str(line) for line in sorted(lines))))

        confirmed = messagebox.askyesno(
            "Remove object",
            "Remove the selected object and its subobjects?\n\n{}".format("\n".join(summary)),
        )
        if not confirmed:
            return

        self._remember_current_buffer()
        affected_current_file = False
        for path, lines_to_remove in lines_by_path.items():
            if path in self.file_buffers:
                content = self.file_buffers[path]
            elif path.exists():
                content = _read_text(path)
            else:
                continue

            original_lines = content.splitlines(True)
            kept_lines = [
                line_text
                for index, line_text in enumerate(original_lines, start=1)
                if index not in lines_to_remove
            ]
            new_content = "".join(kept_lines)
            self.file_buffers[path] = new_content
            path.write_text(new_content, encoding="utf-8")
            if self.current_edit_path == path:
                affected_current_file = True

        if affected_current_file and self.current_edit_path is not None:
            new_content = self.file_buffers[self.current_edit_path]
            self.editor_text.delete("1.0", "end")
            self.editor_text.insert("1.0", new_content)

        self.status_var.set("Removed object subtree")
        self._refresh_startup_tree()

    def _edit_selected_object(self, preferred_field: str = "") -> None:
        from tkinter import messagebox

        obj = self._selected_editable_object()
        if obj is None:
            messagebox.showinfo("Invalid selection", "Select an object node to edit.")
            return
        editable_kinds = self._editable_object_kinds()
        if obj.kind not in editable_kinds:
            messagebox.showinfo("Unsupported object", "Editing is not implemented for {} objects.".format(obj.kind))
            return

        current_values = self._object_detail_map(obj)
        self._apply_object_update(obj, current_values, preferred_field=preferred_field)

    def _edit_selected_parameter(self, event=None) -> Optional[str]:
        from tkinter import simpledialog, messagebox

        if event is not None:
            row_id = self.param_tree.identify_row(event.y)
            if row_id:
                self.param_tree.selection_set(row_id)
                self.param_tree.focus(row_id)

        obj = self._selected_editable_object()
        if obj is None:
            return "break"

        selected = self.param_tree.selection()
        if not selected:
            return "break"

        item_id = selected[0]
        key = self.param_tree.item(item_id, "text")
        values = self.param_tree.item(item_id, "values")
        current_value = values[0] if values else ""

        protected = {"TYPE", "TITLE", "SOURCE"}
        editable_map = self._object_detail_map(obj)
        if key in protected or key not in editable_map:
            messagebox.showinfo("Read-only parameter", "{} is not directly editable here.".format(key))
            return "break"

        new_value = simpledialog.askstring(
            "Edit Parameter",
            "Set {}:".format(key),
            initialvalue=current_value,
            parent=self.root,
        )
        if new_value is None:
            return "break"

        updated_values = dict(editable_map)
        updated_values[key] = new_value
        self._apply_direct_object_update(obj, updated_values)
        return "break"

    def _edit_selected_tree_entry(self, _event=None) -> Optional[str]:
        from tkinter import simpledialog, messagebox

        selected = self.startup_tree.selection()
        if not selected:
            return "break"

        entry = self.startup_item_map.get(selected[0])
        if entry is None:
            return "break"

        entry_type, payload = entry
        if entry_type in {"object", "detail-group", "linked-detail-group"}:
            self._edit_selected_object()
            return "break"

        if entry_type not in {"detail", "linked-file", "linked-detail"}:
            return "break"

        obj = payload
        editable_map = self._object_detail_map(obj)
        item_id = selected[0]
        key = self._tree_text_logical_name(self.startup_tree.item(item_id, "text"))
        current_values = self.startup_tree.item(item_id, "values")
        current_value = current_values[0] if current_values else ""

        if entry_type == "linked-file":
            key = "FILE"
            current_value = editable_map.get("FILE", current_value)

        if obj.kind == "ecmc_command" and key in {"WRAPPER", "COMMAND"}:
            self._edit_selected_object()
            return "break"

        if key not in editable_map:
            messagebox.showinfo("Read-only entry", "{} is not directly editable here.".format(key))
            return "break"

        new_value = simpledialog.askstring(
            "Edit {}".format(key),
            "Set {}:".format(key),
            initialvalue=current_value,
            parent=self.root,
        )
        if new_value is None:
            return "break"

        updated_values = dict(editable_map)
        updated_values[key] = new_value
        self._apply_direct_object_update(obj, updated_values)
        return "break"

    def _on_startup_tree_selected(self, _event=None) -> None:
        selected = self.startup_tree.selection()
        if not selected:
            return
        entry = self.startup_item_map.get(selected[0])
        if entry is None:
            return
        entry_type, payload = entry
        self._set_editor_tree_highlight(selected[0])
        self._populate_param_tree_for_entry(entry_type, payload)
        self._refresh_context_panel(entry)
        if self._suppress_tree_open_on_select:
            return
        self._show_tree_entry_in_editor(entry)

    def _show_validation_results(self, startup_path: Path, result: ValidationResult) -> None:
        self._populate_issues(startup_path, result)
        error_count = sum(1 for issue in result.issues if issue.severity == "error")
        warning_count = sum(1 for issue in result.issues if issue.severity == "warning")
        self.validation_summary_var.set(
            "{}: {} error(s), {} warning(s), {} reference(s)".format(
                startup_path.name,
                error_count,
                warning_count,
                len(result.references),
            )
        )
        self._set_log_panel_visible(True)

    def _show_latest_results(self) -> None:
        if self.log_visible:
            self._hide_log_panel()
            return
        startup_value = self.startup_var.get().strip()
        if self.latest_result is None or not startup_value:
            self.validation_summary_var.set("No validation results yet.")
            self._set_log_panel_visible(True)
            return
        self._show_validation_results(Path(startup_value).expanduser().resolve(), self.latest_result)

    def _populate_issues(self, startup_path: Path, result: ValidationResult) -> None:
        if self.validation_issue_tree is None:
            return

        self.issue_item_map.clear()
        self.validation_issue_tree.delete(*self.validation_issue_tree.get_children(""))

        sorted_issues = sorted(
            result.issues,
            key=lambda issue: (0 if issue.severity == "error" else 1, str(issue.source), issue.line, issue.message),
        )
        if not sorted_issues:
            sorted_issues = [
                ValidationIssue(
                    severity="info",
                    source=startup_path,
                    line=1,
                    message="No validation issues found.",
                )
            ]

        for index, issue in enumerate(sorted_issues):
            location = "{}:{}".format(self._relative_display(issue.source), issue.line)
            item_id = self.validation_issue_tree.insert(
                "",
                "end",
                values=(issue.severity.upper(), location, issue.message),
                tags=(issue.severity,),
            )
            self.issue_item_map[item_id] = issue
            if index == 0:
                self.validation_issue_tree.selection_set(item_id)

    def _on_issue_selected(self, _event=None) -> None:
        if self.validation_issue_tree is None:
            return
        selected = self.validation_issue_tree.selection()
        if not selected:
            return
        issue = self.issue_item_map.get(selected[0])
        if issue is None or issue.severity == "info":
            return
        self._open_file_in_editor(issue.source, line=issue.line)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ecmc Engineering Studio")
    parser.add_argument(
        "--startup",
        default="",
        help="Startup file to open immediately.",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()

    initial_startup = Path(args.startup).expanduser().resolve() if args.startup else None

    try:
        import tkinter as tk
    except Exception as exc:
        print(f"GUI unavailable: {exc}", file=sys.stderr)
        return 2

    root = tk.Tk()
    ValidatorApp(root, initial_startup=initial_startup)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

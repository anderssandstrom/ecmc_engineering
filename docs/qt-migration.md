# Qt engineering workspace

The Qt workspace uses the existing startup parser, repository inventory and
validator. `engineering/ecmc_project_commands.py` handles source command values and rendering;
`engineering/ecmc_object_editor_qt.py` supplies field dialogs and tree actions. The shared parser and validator live in `engineering/ecmc_project_backend.py`.
Qt is the sole graphical workspace.

## Available

- Create IOC project folders with matching `_startup.cmd` and `_parameters.yaml`
  files, or create standalone startup files. New configuration files use `cfg/`.
- Open projects, edit source and linked files, save all, and validate
  in-memory edits. Save checks for externally modified files before writing.
- Object hierarchy: slave components/configuration, axis encoders, PLC variables.
- Right-click add/edit, insert before/after, add child, copy/paste, remove,
  move, add macro, copy macros, and linked-file navigation.
- Field dialogs for all recognised kinds, including Require, slaves,
  components, axes, encoders, PLCs, plugins, data storage, SDOs, data items,
  state machines, substitutions, PVT, LUTs, and ECMC commands.
  Master selection belongs in the Require macros (`MASTER_ID`); Add Master is
  omitted, while existing master commands remain readable and editable.
- Raw and resolved properties, source/script context, object filtering, and
  clickable validation results.
- Object-action undo/redo, unsaved-change prompts, and starter linked files.
- Embedded IOC navigator and selected-axis/slave online tool launch actions.

## Editor assistance

- Searchable ECMC command signature chooser with editable arguments.
- Ctrl+Space completion for literal or unambiguous macro-based EtherCAT addresses in YAML and PLC.
- Macro hover estimates and searchable offline EtherCAT entry browser.
- Hardware-aware component and channel suggestions, drive/encoder selection and limit input suggestions.

## Follow-up features

- Targeted validation fixes and richer project navigation as needed.
- Controller hardware discovery/import.
- Persistent workspace settings deferred.
- Hardware-specific YAML generation and profile integration.

## Behaviour to know

- Object changes remain unsaved until Save All, including newly created linked
  files. Copy/paste does not duplicate referenced files or renumber IDs; validate
  after pasting to detect duplicate identities.
- Undo Object Action refuses to overwrite subsequent source-text edits. Undo
  those text edits first, then undo the object action.
- Moving a group preserves its contiguous command block. Interleaved groups and
  continued commands must be edited in the source editor.
- Dialog values come from original source, never resolved macro values. Unchanged
  accepted dialogs do not reformat the command. Custom script targets and trailing
  comments are preserved for supported script-execution forms; other invocation
  forms remain editable as text.
- Headless tests exercise actual modal Qt dialogs, source round trips, tree
  actions, save handling, and launch argument routing. Online targets are mocked;
  tests do not connect to controllers.

## Later integration

The Qt **Simulate** button launches the current saved startup file through
`ecmc_podman/run-sim.sh`, using `ecmc-dev:portable`, IOC name `SIMIOC`, and
`--hardware-sim`. The Simulation tab exposes logs and an IOC shell command field,
graceful stop, and **Open Online Tools** for a localhost IOC navigator. Regression
tests cover launch arguments, save handling, console I/O, and online-tool routing
without starting a real container. Runtime validation against a real image is
still needed. Controller slave discovery/import remains a follow-up feature.

"""Pure advisory rules. Cached health is not evidence of current safe motion."""

def suggest(axes, hardware):
    notes = ["Cached Navigator observations only; verify current status before acting."]
    status = axes[0] if len(axes) == 1 else ""
    if status.startswith("Error"):
        notes.append(f"Axis: {status}. Inspect Axis Expert error ID and interlocks before resetting.")
    elif status == "Disabled":
        notes.append("Axis disabled. Check enable prerequisites and safety interlocks; do not enable automatically.")
    elif status == "Enabled":
        notes.append("Axis was observed enabled. Verify actual position, limits and safe travel independently.")
    else:
        notes.append("Axis status unavailable or ambiguous. Inspect the axis row in Navigator with health monitoring enabled.")
    faults = [(sid, state) for sid, state in hardware if state in ("Offline", "Not OP")]
    if faults:
        notes.append("Observed EtherCAT faults: " + ", ".join(f"{sid}: {state}" for sid, state in faults))
        notes.append("Inspect master/slave diagnostics and confirm axis hardware mapping; correlation does not establish cause.")
    unknown = sum(state not in ("OP", "Offline", "Not OP") for _, state in hardware)
    if unknown or not hardware:
        notes.append("Hardware coverage incomplete; inspect relevant slave rows. No healthy-system conclusion is possible.")
    elif not faults:
        notes.append("Discovered slave rows were observed OP; this does not verify wiring, encoder feedback or safety.")
    return notes

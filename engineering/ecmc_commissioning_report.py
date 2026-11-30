"""Render manual commissioning evidence without inferring acceptance."""
from datetime import datetime, timezone


def render_report(prefix, axis_id, title, steps, observations, notes):
    lines = [
        "# Axis commissioning summary", "",
        f"Exported (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"IOC target: {prefix}", f"Axis ID: {axis_id}", f"Axis: {title}", "",
        "Manual review only. This document is not a safety or acceptance certificate.",
        "", "## Checklist", "",
    ]
    lines.extend(f"- [{'x' if reviewed else ' '}] {name}" for name, reviewed in steps)
    lines.extend(["", "## Cached diagnostic observations", ""])
    lines.extend(f"- {item}" for item in observations)
    if not observations:
        lines.append("No diagnostic review captured.")
    lines.extend(["", "## Operator notes and measurement references", "",
                  notes.strip() or "No operator notes recorded.", "",
                  "Measurement results are not automatically imported or verified.", ""])
    return "\n".join(lines)

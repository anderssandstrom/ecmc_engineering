"""Conservative, read-only comparison of project objects and IOC inventory."""
from collections import defaultdict
from dataclasses import dataclass
import re
from decimal import Decimal, InvalidOperation


@dataclass(frozen=True)
class Difference:
    group: str
    identifier: str
    configured: str
    discovered: str
    status: str
    source: object = None
    line: int = 0


GROUPS = (
    ("EtherCAT slaves", "slave", "hardware", "SLAVE_ID", "HW_DESC"),
    ("Motion axes", "axis", "axes", "AXIS_ID", "AX_NAME"),
    ("PLCs", "plc", "plcs", "PLC_ID", ""),
    ("State machines", "master_slave_sm", "state_machines", "SM_ID", ""),
)


def numeric_id(value):
    value = str(value if value is not None else "").strip()
    return str(int(value)) if re.fullmatch(r"[0-9]+", value) else None


def resolved(value):
    value = str(value or "").strip()
    return value if value and "$" not in value and not value.startswith("<") else ""


def compare_inventory(objects, snapshot):
    """Compare explicit IDs only; absence is not proof of a missing object."""
    objects = list(objects)
    rows = []
    for label, kind, field, id_key, name_key in GROUPS:
        configured = defaultdict(list)
        online = defaultdict(list)
        for obj in objects:
            if obj.kind != kind:
                continue
            details = dict(obj.details)
            identifier = numeric_id(details.get(id_key))
            if identifier is None:
                rows.append(Difference(label, str(details.get(id_key, "—")),
                    obj.title, "—", "Unresolved / implicit ID", obj.source, obj.line))
                continue
            configured[identifier].append(obj)
        available = snapshot is not None and field in snapshot
        if available:
            for item in snapshot[field]:
                identifier = numeric_id(item.get("id"))
                if identifier is not None:
                    online[identifier].append(item)
                else:
                    rows.append(Difference(label, "—", "—", str(item.get("name", "")),
                                           "Unresolved runtime ID"))
        for identifier in sorted(configured.keys() | online.keys(), key=int):
            expected = configured[identifier]
            observed = online[identifier]
            if not expected:
                for item in observed:
                    rows.append(Difference(label, identifier, "—", str(item.get("name", "")),
                                           "Not matched in project"))
                continue
            for obj in expected:
                details = dict(obj.details)
                name = resolved(details.get(name_key)) if name_key else ""
                actual = str(observed[0].get("name", "")) if len(observed) == 1 else ""
                if len(expected) > 1 or len(observed) > 1:
                    status = "Ambiguous ID"
                elif not available:
                    status = "Inventory unavailable"
                elif not observed:
                    status = "Not discovered"
                elif name_key and name and actual and actual not in (
                        "Slave " + identifier, "Axis " + identifier):
                    if kind == "slave":
                        # HW_DESC includes PDO/profile suffixes not always present in HWType.
                        left, right = name.upper(), actual.upper()
                        status = ("Type consistent (not verified)" if left == right or
                                  left.startswith(right + "_") or right.startswith(left + "_")
                                  else "Check hardware type")
                    else:
                        status = "ID and name match" if name == actual else "Check axis name"
                else:
                    status = "ID match only"
                rows.append(Difference(label, identifier, name or obj.title,
                                       actual or "—", status, obj.source, obj.line))
    return rows


def _decimal(value):
    try:
        number = Decimal(str(value).strip())
        return number if number.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def compare_startup_parameters(objects, snapshot):
    """Compare explicit ecmccfg startup settings to reported configuration PVs."""
    general = {}
    for group in (snapshot or {}).get("ecmc", []):
        if group.get("name") == "General":
            for item in group.get("items", []):
                general[item.get("label")] = item.get("value")
    requires = [obj for obj in objects if obj.kind == "require"
                and dict(obj.details).get("MODULE") == "ecmccfg"]
    rows = []
    for key, label, unit in (("EC_RATE", "Realtime rate", "Hz"),
                             ("MASTER_ID", "EtherCAT master", ""),
                             ("ENG_MODE", "Engineering mode", "")):
        actual = general.get(label)
        for obj in requires:
            configured = dict(obj.linked_file_details).get(key)
            if configured is None:
                continue
            expected_number = _decimal(configured)
            actual_number = _decimal(actual)
            if key == "ENG_MODE":
                boolean = {"yes": 1, "no": 0, "true": 1, "false": 0}
                actual_number = boolean.get(str(actual).strip().lower(), actual_number)
            if len(requires) != 1:
                status = "Ambiguous startup scope"
            elif expected_number is None:
                status = "Unresolved parameter"
            elif actual_number is None:
                status = "Runtime value unavailable"
            elif expected_number == actual_number:
                status = "Parameter match"
            else:
                status = "Check startup parameter"
            suffix = " " + unit if unit else ""
            rows.append(Difference("Startup parameters", key,
                str(configured) + suffix, str(actual) + suffix if actual_number is not None else "—",
                status, obj.source, obj.line))
    return rows


def compare_axis_parameters(yaml_text, macros, snapshot, source=None):
    """Compare explicit scalar YAML settings only; never evaluate expressions or write."""
    from . import ecmc_project_backend as core
    from collections import Counter
    import math
    # Reuse cfg_tool's unit conversion rules rather than inventing a second model.
    import ecmc_parameter_conversion as units
    entries = [e for e in core._parse_simple_yaml_paths(yaml_text) if e.value is not None]
    counts = Counter(e.path for e in entries)
    expected = {e.path: core._normalize_value(core._expand_text_macros(e.value, macros))
                for e in entries if counts[e.path] == 1}
    raw = (snapshot or {}).get("raw_values", {})
    conversion = (snapshot or {}).get("conversion", {})
    rows = []
    for e in entries:
        path = e.path
        value = expected.get(path, "")
        canonical = units.REVERSE.get(path, path)
        actual = raw.get(canonical)
        display = str(actual) if actual is not None else "—"
        if counts[path] != 1 or (canonical != path and canonical in expected) or (path in units.ALIASES and units.ALIASES[path] in expected):
            status = "Ambiguous parameter"
        elif not value or "$" in value or "{{" in value or value.startswith(("<", "[", "{", "*", "&", "|", ">")) or value.lower() in ("null", "~"):
            status = "Unresolved / unsupported value"
        elif actual is None:
            status = "Readback unavailable"
        else:
            target = value
            try:
                if path in units.REVERSE:
                    group = canonical.rsplit(".", 1)[0]
                    kp = None
                    if canonical in units.PID:
                        kp = expected.get(group + ".Kp")
                        if kp is None or counts[group + ".Kp"] != 1:
                            raise ValueError("Explicit configured Kp required")
                    if "rate_error" in conversion:
                        raise ValueError("Rate unavailable")
                    target = units.to_runtime(path, value, conversion.get("rate"), kp)
                    display = units.from_runtime(path, actual, conversion.get("rate"),
                                                 raw.get(group + ".Kp"))
                def scalar(v):
                    v = str(v).strip()
                    return {"true": "1", "false": "0"}.get(v.lower(), v)
                left, right = scalar(target), scalar(actual)
                a, b = _decimal(left), _decimal(right)
                match = (math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
                         if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))
                         else left == right)
                status = "Match" if match else "Difference"
            except (ValueError, TypeError, OverflowError):
                status = "Conversion unavailable"
        configured = e.value if value == core._normalize_value(e.value) or not value else e.value + " → " + value
        rows.append(Difference("Axis parameters", path, configured, display, status, source, e.line))
    return rows

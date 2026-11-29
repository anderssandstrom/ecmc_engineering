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

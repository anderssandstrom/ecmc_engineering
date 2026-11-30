#!/usr/bin/env python3
"""
ecmc Engineering Studio.

The tool opens a startup file, shows it in an editor, and validates local
project references such as YAML, PLC, and nested script files. Validation is
intentionally conservative: it focuses on file existence and known hardware
descriptors without trying to fully execute IOC shell logic.
"""

from typing import Dict, List, Optional, Set, Tuple

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from datetime import datetime
from .compat_dataclasses import dataclass, field
from pathlib import Path


SCRIPT_EXTENSIONS = {".cmd", ".script", ".iocsh"}
PATH_SUFFIXES = {
    ".ax",
    ".cfg",
    ".cmd",
    ".iocsh",
    ".pax",
    ".plc",
    ".req",
    ".script",
    ".subs",
    ".substitutions",
    ".template",
    ".txt",
    ".yaml",
    ".yml",
}
COMMENT_PREFIXES = ("#", "#-")
SCRIPT_EXEC_MARKERS = ("${SCRIPTEXEC}", "$(SCRIPTEXEC)", "iocshLoad", "runScript")
KNOWN_IOCSH_COMMANDS = {
    "dbLoadDatabase",
    "dbLoadRecords",
    "dbLoadTemplate",
    "ecmcConfig",
    "ecmcConfigOrDie",
    "ecmcEpicsEnvSetCalc",
    "ecmcEpicsEnvSetCalcTernary",
    "ecmcExit",
    "ecmcFileExist",
    "epicsEnvSet",
    "epicsEnvShow",
    "epicsEnvUnset",
    "iocshLoad",
    "on",
    "require",
    "runScript",
    "system",
}

PAIR_RE = re.compile(
    r"(?P<key>[A-Z_]+)\s*=\s*(?P<value>\"[^\"]*\"|'[^']*'|[^,\s)]+)",
    re.IGNORECASE,
)
MACRO_REF_RE = re.compile(r"\$\{([A-Za-z0-9_]+)(=([^}]*))?\}|\$\(([A-Za-z0-9_]+)(=([^\)]*))?\)")
EC_LINK_RE = re.compile(r"\bec(?P<master>\d+)\.s(?P<slave>\d+)\.(?P<entry>[A-Za-z_][A-Za-z0-9_]*)")
PLC_SYMBOL_RE = re.compile(r"\b(?P<scope>static|global)\.(?P<name>[A-Za-z_][A-Za-z0-9_]*)\b")
PLC_VAR_DECL_RE = re.compile(
    r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*(?P<scope>static|global)\.(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*;?\s*$"
)
GENERIC_EC_ENTRY_NAMES = {"ONE", "ZERO", "slavestatus"}


@dataclass(frozen=True)
class FileReference:
    source: Path
    target: Path
    kind: str
    line: int
    exists: bool


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    source: Path
    line: int
    message: str
    target: Optional[Path] = None


@dataclass
class ValidationResult:
    issues: List[ValidationIssue]
    references: List[FileReference]
    visited_files: List[Path]


@dataclass
class StartupObject:
    kind: str
    source: Path
    line: int
    title: str
    summary: str
    slave_id: Optional[int] = None
    parent_slave_id: Optional[int] = None
    parent_axis_line: Optional[int] = None
    parent_plc_id: Optional[int] = None
    linked_file: Optional[Path] = None
    details: List[Tuple[str, str]] = field(default_factory=list)
    command_details: List[Tuple[str, str]] = field(default_factory=list)
    linked_file_details: List[Tuple[str, str]] = field(default_factory=list)


@dataclass
class StartupFileNode:
    path: Path
    parent_path: Optional[Path]
    parent_line: int
    objects: List[StartupObject] = field(default_factory=list)


@dataclass
class StartupTreeModel:
    files: List[StartupFileNode]


@dataclass
class RepositoryInventory:
    ecmccfg_root: Optional[Path]
    ecmccomp_root: Optional[Path]
    ecmc_root: Optional[Path]
    module_scripts: Dict[str, List[Path]]
    module_macro_specs: Dict[str, "MacroSpec"]
    module_macro_usage: Dict[str, "FileMacroUsage"]
    hardware_descs: Set[str]
    hardware_component_types: Dict[str, str]
    hardware_configs: Dict[str, List[Path]]
    hardware_entries: Dict[str, Set[str]]
    component_definitions: Dict[str, "ComponentDefinition"]
    component_support: Dict[str, Dict[str, "ComponentSupport"]]
    ecmc_command_definitions: Dict[str, List["EcmcCommandDefinition"]]
    known_commands: Set[str]
    ecb_schema: Optional[Dict[str, object]]


@dataclass
class MacroSpec:
    allowed: Set[str]
    required: Set[str]


@dataclass
class FileMacroUsage:
    used: Set[str]
    required: Set[str]


@dataclass(frozen=True)
class ComponentDefinition:
    name: str
    path: Path
    comp_type: str


@dataclass(frozen=True)
class ComponentSupport:
    comp_hw_type: str
    comp_type: str
    path: Path
    supported_macros: Set[str]
    channel_count: Optional[int]


@dataclass(frozen=True)
class EcmcCommandDefinition:
    command_name: str
    syntax: str
    function_name: str
    brief: str
    header: Optional[Path]


@dataclass
class ParsedMappingLine:
    path: str
    value: Optional[str]
    line: int


@dataclass(frozen=True)
class ExpandedTextLine:
    source: Path
    line: int
    text: str


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _find_ecmccfg_root(anchor: Optional[Path] = None) -> Optional[Path]:
    repo_root = _repository_root()
    candidate = repo_root / "ecmccfg"
    if (candidate / "hardware").is_dir() and (candidate / "scripts").is_dir():
        return candidate
    if (repo_root / "hardware").is_dir() and (repo_root / "scripts").is_dir():
        return repo_root
    return None


def _find_ecmccomp_root(ecmccfg_root: Optional[Path], anchor: Optional[Path] = None) -> Optional[Path]:
    repo_root = _repository_root()
    candidate = repo_root / "ecmccomp"
    if (
        (candidate / "scripts" / "applyComponent.cmd").exists()
        and ((candidate / "drive_slaves").is_dir() or (candidate / "motors").is_dir())
    ):
        return candidate
    if (
        (repo_root / "scripts" / "applyComponent.cmd").exists()
        and ((repo_root / "drive_slaves").is_dir() or (repo_root / "motors").is_dir())
    ):
        return repo_root
    return None


def _find_ecmc_root(ecmccfg_root: Optional[Path], anchor: Optional[Path] = None) -> Optional[Path]:
    repo_root = _repository_root()
    candidate = repo_root / "ecmc"
    if (candidate / "devEcmcSup" / "com" / "ecmcCmdParser.c").exists():
        return candidate
    if (repo_root / "devEcmcSup" / "com" / "ecmcCmdParser.c").exists():
        return repo_root
    return None


def _index_by_name(paths: List[Path]) -> Dict[str, List[Path]]:
    indexed: Dict[str, List[Path]] = {}
    for path in sorted(paths):
        indexed.setdefault(path.name, []).append(path)
    return indexed


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    current: List[str] = []
    single = False
    double = False
    brace_depth = 0

    for char in text:
        if char == "'" and not double:
            single = not single
        elif char == '"' and not single:
            double = not double
        elif char in "({[" and not single and not double:
            brace_depth += 1
        elif char in ")}]" and not single and not double and brace_depth > 0:
            brace_depth -= 1

        if char == sep and not single and not double and brace_depth == 0:
            piece = "".join(current).strip()
            if piece:
                parts.append(piece)
            current = []
            continue

        current.append(char)

    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_argument_header(text: str) -> MacroSpec:
    match = re.search(r"^#-\s*Arguments:\s*(.+)$", text, re.MULTILINE)
    if not match:
        return MacroSpec(set(), set())

    allowed: Set[str] = set()
    required: Set[str] = set()
    remainder = match.group(1).strip()
    optional_ranges = [(m.start(), m.end()) for m in re.finditer(r"\[[^\]]*\]", remainder)]

    def is_optional(index: int) -> bool:
        return any(start <= index < end for start, end in optional_ranges)

    for part in _split_top_level(remainder):
        token = part.strip()
        if not token:
            continue
        optional = is_optional(remainder.find(token))
        token = token.strip("[] ").strip()
        if "=" in token:
            token = token.split("=", 1)[0].strip()
        if token.startswith("["):
            token = token[1:].strip()
        if token.endswith("]"):
            token = token[:-1].strip()
        if token.lower() in {"n/a", "none"}:
            continue
        if not token:
            continue
        allowed.add(token)
        if not optional:
            required.add(token)
    return MacroSpec(allowed, required)


def _parse_param_names(text: str) -> Set[str]:
    params: Set[str] = set()
    for line in text.splitlines():
        match = re.search(r"\\param\s+([A-Z0-9_]+)", line)
        if match:
            params.add(match.group(1).strip())
    return params


def _parse_optional_macro_doc_names(text: str) -> Set[str]:
    params: Set[str] = set()
    in_block = False
    for line in text.splitlines():
        if re.search(r"Macros\s*\(optional\)", line, re.IGNORECASE):
            in_block = True
            continue
        if not in_block:
            continue
        stripped = line.strip()
        if not stripped.startswith("#-d"):
            break
        match = re.search(r"#-d\s+([A-Z0-9_]+)\s*:", stripped)
        if match:
            params.add(match.group(1).strip())
            continue
        if stripped == "#-d":
            continue
        if params:
            break
    return params


def _parse_argument_section_spec(text: str) -> MacroSpec:
    allowed: Set[str] = set()
    required: Set[str] = set()
    in_block = False
    current_section = ""

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not in_block:
            if re.match(r"#-\s*Arguments\b", stripped, re.IGNORECASE):
                in_block = True
            continue

        if not stripped.startswith("#-"):
            break
        content = stripped[2:].strip()
        if not content:
            continue

        section_match = re.match(r"\[(mandatory|optional|set by module)\]", content, re.IGNORECASE)
        if section_match:
            current_section = section_match.group(1).lower()
            continue

        if current_section not in {"mandatory", "optional"}:
            continue

        name_match = re.match(r"([A-Z][A-Z0-9_]+)\b", content)
        if not name_match:
            continue
        name = name_match.group(1).strip()
        remainder = content[name_match.end() :].strip()
        if remainder and not remainder.startswith("="):
            continue
        allowed.add(name)
        if current_section == "mandatory":
            required.add(name)

    return MacroSpec(allowed, required)


def _build_macro_spec(path: Path) -> MacroSpec:
    try:
        text = _read_text(path)
    except Exception:
        return MacroSpec(set(), set())

    header_spec = _parse_argument_header(text)
    section_spec = _parse_argument_section_spec(text)
    param_names = _parse_param_names(text)
    optional_macro_names = _parse_optional_macro_doc_names(text)
    allowed = set(header_spec.allowed) | set(section_spec.allowed) | param_names | optional_macro_names
    required = set(header_spec.required) | set(section_spec.required)
    return MacroSpec(allowed, required)


def _build_macro_usage(path: Path) -> FileMacroUsage:
    try:
        return _scan_file_macro_usage(_read_text(path))
    except Exception:
        return FileMacroUsage(set(), set())


def _build_repository_inventory(ecmccfg_root: Optional[Path]) -> RepositoryInventory:
    if ecmccfg_root is None:
        return RepositoryInventory(
            ecmccfg_root=None,
            ecmccomp_root=None,
            ecmc_root=None,
            module_scripts={},
            module_macro_specs={},
            module_macro_usage={},
            hardware_descs=set(),
            hardware_component_types={},
            hardware_configs={},
            hardware_entries={},
            component_definitions={},
            component_support={},
            ecmc_command_definitions={},
            known_commands=set(KNOWN_IOCSH_COMMANDS),
            ecb_schema=None,
        )

    module_script_paths = sorted((ecmccfg_root / "scripts").rglob("*.cmd"))
    startup_cmd = ecmccfg_root / "startup.cmd"
    if startup_cmd.exists():
        module_script_paths.append(startup_cmd)
    hardware_paths = sorted((ecmccfg_root / "hardware").rglob("ecmc*.cmd"))

    hardware_descs: Set[str] = set()
    for path in hardware_paths:
        stem = path.stem
        if stem.lower().startswith("ecmc") and len(stem) > 4:
            hardware_descs.add(stem[4:])

    schema_path = ecmccfg_root / "scripts" / "jinja2" / "ecbSchema.json"
    ecb_schema = None
    if schema_path.exists():
        try:
            ecb_schema = json.loads(schema_path.read_text(encoding="utf-8"))
        except Exception:
            ecb_schema = None

    hardware_index = _index_by_name(hardware_paths)
    hardware_component_types = _build_hardware_component_type_inventory(hardware_index)
    ecmccomp_root = _find_ecmccomp_root(ecmccfg_root)
    ecmc_root = _find_ecmc_root(ecmccfg_root)
    component_definitions, component_support = _build_component_library_inventory(ecmccomp_root)
    ecmc_command_definitions = _build_ecmc_command_inventory(ecmc_root)

    return RepositoryInventory(
        ecmccfg_root=ecmccfg_root.resolve(),
        ecmccomp_root=ecmccomp_root.resolve() if ecmccomp_root is not None else None,
        ecmc_root=ecmc_root.resolve() if ecmc_root is not None else None,
        module_scripts=_index_by_name(module_script_paths),
        module_macro_specs={path.name: _build_macro_spec(path) for path in module_script_paths},
        module_macro_usage={path.name: _build_macro_usage(path) for path in module_script_paths},
        hardware_descs=hardware_descs,
        hardware_component_types=hardware_component_types,
        hardware_configs=hardware_index,
        hardware_entries=_build_hardware_entry_inventory(hardware_index),
        component_definitions=component_definitions,
        component_support=component_support,
        ecmc_command_definitions=ecmc_command_definitions,
        known_commands=_scan_known_commands(ecmccfg_root),
        ecb_schema=ecb_schema,
    )


def _extract_cfg_call_args(text: str, call_name: str) -> List[str]:
    marker = f"Cfg.{call_name}("
    start = text.find(marker)
    if start < 0:
        return []
    remainder = text[start + len(marker) :]
    end = remainder.rfind(")")
    if end < 0:
        return []
    return _split_top_level(remainder[:end])


def _looks_like_entry_name(token: str) -> bool:
    cleaned = _strip_wrapper_pairs(_normalize_value(token))
    if not cleaned:
        return False
    if re.fullmatch(r"[-+]?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)", cleaned):
        return False
    return bool(re.search(r"[A-Za-z_]", cleaned) or "${" in cleaned or "$(" in cleaned)


def _extract_named_cfg_argument(args: List[str]) -> str:
    for token in reversed(args):
        cleaned = _strip_wrapper_pairs(_normalize_value(token))
        if _looks_like_entry_name(cleaned):
            return cleaned
    return ""


def _extract_hardware_entry_names(
    hardware_path: Path,
    hardware_index: Dict[str, List[Path]],
    active_stack: Tuple[Path, ...] = (),
) -> Set[str]:
    resolved = hardware_path.resolve()
    if resolved in active_stack:
        return set()

    try:
        text = _read_text(resolved)
    except Exception:
        return set()

    entries: Set[str] = set()
    child_stack = (*active_stack, resolved)

    for raw_line in text.splitlines():
        line = _strip_inline_comment(raw_line)
        if not line.strip():
            continue

        for call_name in ("EcAddEntryComplete", "EcAddEntryDT", "EcAddDataDT", "WriteEcEntryIDString"):
            args = _extract_cfg_call_args(line, call_name)
            if not args:
                continue
            name = _extract_named_cfg_argument(args)
            if name:
                entries.add(name)

        if "addEcDataItem.cmd" in line:
            payload = _extract_script_call_macro_text(line)
            payload_pairs, _malformed = _parse_macro_payload(payload)
            name = next((value for key, value in payload_pairs if key == "NAME" and value), "")
            if name:
                entries.add(name)

        nested_target = _extract_script_target(line)
        nested_name = _extract_module_script_name(nested_target)
        if nested_name in hardware_index:
            for nested_path in hardware_index[nested_name]:
                entries.update(_extract_hardware_entry_names(nested_path, hardware_index, child_stack))

    return entries


def _build_hardware_entry_inventory(hardware_index: Dict[str, List[Path]]) -> Dict[str, Set[str]]:
    inventory: Dict[str, Set[str]] = {}

    for file_name, paths in hardware_index.items():
        stem = Path(file_name).stem
        if not stem.lower().startswith("ecmc") or len(stem) <= 4:
            continue
        hw_desc = stem[4:]
        hw_entries = inventory.setdefault(hw_desc, set())
        for path in paths:
            hw_entries.update(_extract_hardware_entry_names(path, hardware_index))

    return inventory


def _parse_epics_env_assignment(line: str) -> Optional[Tuple[str, str]]:
    stripped = _strip_inline_comment(line).strip()
    if not stripped.startswith("epicsEnvSet("):
        return None
    inner = stripped[len("epicsEnvSet(") :]
    if ")" not in inner:
        return None
    inner = inner.rsplit(")", 1)[0].strip()
    parts = _split_top_level(inner)
    if len(parts) >= 2:
        name = _normalize_value(parts[0])
        value = _normalize_value(",".join(parts[1:]))
    else:
        match = re.match(r'(".*?"|\'.*?\'|\S+)\s+(.+)$', inner)
        if not match:
            return None
        name = _normalize_value(match.group(1))
        value = _normalize_value(match.group(2))
    if not re.fullmatch(r"[A-Z0-9_]+", name):
        return None
    return name, value


def _extract_included_cmd_names(text: str) -> List[str]:
    names: List[str] = []
    for raw_line in text.splitlines():
        stripped = _strip_inline_comment(raw_line).strip()
        if not stripped.startswith("<"):
            continue
        match = re.search(r"([A-Za-z0-9_.+-]+\.cmd)\b", stripped)
        if match:
            names.append(match.group(1))
    return names


def _read_cmd_env_assignments(
    path: Path,
    cmd_index: Dict[str, List[Path]],
    stack: Optional[Set[Path]] = None,
) -> Dict[str, str]:
    resolved = path.resolve()
    if stack is None:
        stack = set()
    if resolved in stack:
        return {}
    stack = set(stack)
    stack.add(resolved)

    try:
        text = _read_text(path)
    except Exception:
        return {}

    assignments: Dict[str, str] = {}
    for raw_line in text.splitlines():
        stripped = _strip_inline_comment(raw_line).strip()
        if not stripped:
            continue
        if stripped.startswith("<"):
            for include_name in _extract_included_cmd_names(raw_line):
                for nested_path in cmd_index.get(include_name, []):
                    assignments.update(_read_cmd_env_assignments(nested_path, cmd_index, stack))
            continue
        parsed = _parse_epics_env_assignment(raw_line)
        if parsed is None:
            continue
        key, value = parsed
        assignments[key] = value
    return assignments


def _build_hardware_component_type_inventory(hardware_index: Dict[str, List[Path]]) -> Dict[str, str]:
    inventory: Dict[str, str] = {}
    for file_name, paths in hardware_index.items():
        stem = Path(file_name).stem
        if not stem.lower().startswith("ecmc") or len(stem) <= 4:
            continue
        hw_desc = stem[4:]
        for path in paths:
            assignments = _read_cmd_env_assignments(path, hardware_index)
            comp_type = assignments.get("ECMC_EC_COMP_TYPE", "").strip()
            if comp_type:
                inventory[hw_desc] = comp_type
                break
    return inventory


def _build_component_library_inventory(
    ecmccomp_root: Optional[Path],
) -> Tuple[Dict[str, ComponentDefinition], Dict[str, Dict[str, ComponentSupport]]]:
    if ecmccomp_root is None or not ecmccomp_root.exists():
        return {}, {}

    cmd_paths = sorted(ecmccomp_root.rglob("*.cmd"))
    cmd_index = _index_by_name(cmd_paths)
    ignored_parts = {"scripts", "support", "hw_sdo_scripts", "not_ready"}

    component_definitions: Dict[str, ComponentDefinition] = {}
    component_types: Set[str] = set()
    for path in cmd_paths:
        relative_parts = set(path.relative_to(ecmccomp_root).parts)
        if relative_parts & ignored_parts:
            continue
        assignments = _read_cmd_env_assignments(path, cmd_index)
        comp_type = assignments.get("COMP_TYPE", "").strip()
        if not comp_type:
            continue
        component_definitions[path.stem] = ComponentDefinition(name=path.stem, path=path, comp_type=comp_type)
        component_types.add(comp_type)

    component_support: Dict[str, Dict[str, ComponentSupport]] = {}
    type_candidates = sorted(component_types, key=len, reverse=True)
    for path in cmd_paths:
        relative_parts = set(path.relative_to(ecmccomp_root).parts)
        if relative_parts & ignored_parts:
            continue
        stem = path.stem
        matched_type = ""
        for comp_type in type_candidates:
            if stem.endswith("_" + comp_type):
                matched_type = comp_type
                break
        if not matched_type:
            continue
        comp_hw_type = stem[: -(len(matched_type) + 1)].strip("_")
        if not comp_hw_type:
            continue
        assignments = _read_cmd_env_assignments(path, cmd_index)
        if not any(key in assignments for key in {"SLAVE_SCRIPT", "SLAVE_CHANNELS", "SUPP_MACROS", "SLAVE_TYPE"}):
            continue
        supported_macros = {
            item.strip()
            for item in _normalize_value(assignments.get("SUPP_MACROS", "")).split(",")
            if item.strip()
        }
        component_support.setdefault(comp_hw_type, {})[matched_type] = ComponentSupport(
            comp_hw_type=comp_hw_type,
            comp_type=matched_type,
            path=path,
            supported_macros=supported_macros,
            channel_count=_parse_int_value(assignments.get("SLAVE_CHANNELS", "")),
        )

    return component_definitions, component_support


def _clean_doc_block_lines(block: str) -> List[str]:
    lines: List[str] = []
    for raw_line in block.splitlines():
        cleaned = re.sub(r"^\s*/?\*+\s?", "", raw_line.rstrip())
        cleaned = cleaned.strip()
        if cleaned.endswith("*/"):
            cleaned = cleaned[:-2].rstrip()
        if cleaned:
            lines.append(cleaned)
    return lines


def _extract_doc_brief(block: str) -> str:
    lines = _clean_doc_block_lines(block)
    for line in lines:
        if "\\brief" in line:
            return line.split("\\brief", 1)[1].strip().rstrip("\\n")
        if "@brief" in line:
            return line.split("@brief", 1)[1].strip().rstrip("\\n")
    for line in lines:
        if line.startswith(("\\", "@", "*")):
            continue
        return line.rstrip("\\n")
    return ""


def _extract_parser_comment_syntax(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith(("///", "/*", "*", "//")):
        return ""
    single_line = " ".join(part.strip() for part in text.splitlines())
    match = re.search(r"(Cfg\.[A-Za-z0-9_?]+(?:\([^)]*\)|=[^\"*/]*))", single_line)
    if match:
        return match.group(1).strip()
    match = re.search(r"\"([A-Za-z][A-Za-z0-9_.?]+(?:\([^\"\n]*\)|=[^\"\n]*))\"", single_line)
    if match:
        return match.group(1).strip()
    return ""


def _extract_ecmc_inner_command_name(command_text: str) -> str:
    cleaned = _strip_wrapper_pairs(_normalize_value(command_text)).strip()
    if cleaned.startswith("Cfg."):
        cleaned = cleaned[4:]
    match = re.match(r"([A-Za-z_][A-Za-z0-9_?]*)", cleaned)
    return match.group(1) if match else ""


def _extract_parser_handler_name(lines: List[str], start_index: int) -> str:
    for offset in range(1, 12):
        if start_index + offset >= len(lines):
            break
        line = lines[start_index + offset]
        for pattern in (
            r"\breturn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
            r"SEND_[A-Z_]+\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        ):
            match = re.search(pattern, line)
            if match:
                return match.group(1)
    return ""


def _build_ecmc_function_doc_index(ecmc_root: Optional[Path]) -> Dict[str, Tuple[str, Path]]:
    if ecmc_root is None or not ecmc_root.exists():
        return {}

    doc_index: Dict[str, Tuple[str, Path]] = {}
    pattern = re.compile(
        r"/\*\*(?P<doc>.*?)\*/\s*(?:[A-Za-z_][A-Za-z0-9_\s\*]*?\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\(",
        re.S,
    )
    for header_path in sorted((ecmc_root / "devEcmcSup").rglob("*.h")):
        try:
            text = _read_text(header_path)
        except Exception:
            continue
        for match in pattern.finditer(text):
            name = match.group("name")
            if name in doc_index:
                continue
            brief = _extract_doc_brief(match.group("doc"))
            doc_index[name] = (brief, header_path)
    return doc_index


def _build_ecmc_command_inventory(ecmc_root: Optional[Path]) -> Dict[str, List[EcmcCommandDefinition]]:
    if ecmc_root is None:
        return {}

    parser_path = ecmc_root / "devEcmcSup" / "com" / "ecmcCmdParser.c"
    if not parser_path.exists():
        return {}

    doc_index = _build_ecmc_function_doc_index(ecmc_root)
    try:
        lines = _read_text(parser_path).splitlines()
    except Exception:
        return {}

    command_inventory: Dict[str, List[EcmcCommandDefinition]] = {}
    seen: Set[Tuple[str, str, str]] = set()
    comment_block = ""
    comment_start_index = -1
    for index, line in enumerate(lines):
        stripped = line.strip()
        syntax = ""
        syntax_index = index
        if comment_block:
            comment_block += "\n" + line
            if "*/" in line:
                syntax = _extract_parser_comment_syntax(comment_block)
                syntax_index = comment_start_index
                comment_block = ""
                comment_start_index = -1
        elif stripped.startswith("/*") and "Cfg." in stripped:
            if "*/" in stripped:
                syntax = _extract_parser_comment_syntax(line)
            else:
                comment_block = line
                comment_start_index = index
                continue
        else:
            syntax = _extract_parser_comment_syntax(line)
        if not syntax:
            continue
        command_name = _extract_ecmc_inner_command_name(syntax)
        if not command_name:
            continue
        function_name = _extract_parser_handler_name(lines, syntax_index)
        brief = ""
        header_path: Optional[Path] = None
        if function_name in doc_index:
            brief, header_path = doc_index[function_name]
        key = (command_name, syntax, function_name)
        if key in seen:
            continue
        seen.add(key)
        command_inventory.setdefault(command_name, []).append(
            EcmcCommandDefinition(
                command_name=command_name,
                syntax=syntax,
                function_name=function_name,
                brief=brief,
                header=header_path,
            )
        )

    for definitions in command_inventory.values():
        definitions.sort(key=lambda item: (item.syntax, item.function_name))
    return command_inventory


def _normalize_value(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        return cleaned[1:-1].strip()
    return cleaned.strip("'\"").strip()


def _expand_text_macros(text: str, macros: Dict[str, str], max_passes: int = 10) -> str:
    result = text
    for _ in range(max_passes):
        changed = False

        def replace(match) -> str:
            nonlocal changed
            name = match.group(1) or match.group(4) or ""
            default = match.group(3) if match.group(1) else match.group(6)
            replacement = macros.get(name)
            if replacement is None or replacement == "":
                replacement = default
            if replacement is None:
                return match.group(0)
            replacement = str(replacement)
            if replacement != match.group(0):
                changed = True
            return replacement

        expanded = MACRO_REF_RE.sub(replace, result)
        result = expanded
        if not changed:
            break
    return result


def _parse_int_value(value: str) -> Optional[int]:
    cleaned = _strip_wrapper_pairs(_normalize_value(value))
    if not cleaned:
        return None
    try:
        return int(cleaned, 0)
    except ValueError:
        return None


def _parse_float_value(value: str) -> Optional[float]:
    cleaned = _strip_wrapper_pairs(_normalize_value(value))
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _strip_wrapper_pairs(value: str) -> str:
    cleaned = value.strip()
    while len(cleaned) >= 2:
        if (cleaned[0], cleaned[-1]) in {("(", ")"), ('"', '"'), ("'", "'")}:
            cleaned = cleaned[1:-1].strip()
            continue
        break
    return cleaned


def _strip_inline_comment(line: str) -> str:
    single = False
    double = False
    for index, char in enumerate(line):
        if char == "'" and not double:
            single = not single
        elif char == '"' and not single:
            double = not double
        elif char == "#" and not single and not double:
            if index == 0 or line[index - 1].isspace():
                return line[:index].rstrip()
    return line.rstrip()


def _parse_require_macro_pairs(line: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for match in re.finditer(r'"([^"]*)"|\'([^\']*)\'', line):
        payload = match.group(1) if match.group(1) is not None else match.group(2) or ""
        payload_pairs, _malformed = _parse_macro_payload(payload)
        pairs.extend(payload_pairs)
    return pairs


def _parse_require_invocation(line: str) -> Tuple[str, str, List[Tuple[str, str]]]:
    payload_pairs = _parse_require_macro_pairs(line)
    stripped = _strip_inline_comment(line).strip()
    if not stripped.startswith("require"):
        return "", "", payload_pairs

    remainder = stripped[len("require") :].strip()
    quoted_segments = re.findall(r'"[^"]*"|\'[^\']*\'', remainder)
    for segment in quoted_segments:
        remainder = remainder.replace(segment, " ", 1)

    tokens = [token.strip() for token in re.split(r"[\s,]+", remainder) if token.strip()]
    module_name = tokens[0] if tokens else ""
    version = tokens[1] if len(tokens) > 1 else ""
    return module_name, version, payload_pairs


def _iter_key_values(line: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for match in PAIR_RE.finditer(line):
        key = match.group("key").strip().upper()
        value = _normalize_value(match.group("value"))
        pairs.append((key, value))
    return pairs


def _read_token(text: str, start: int) -> Tuple[str, int]:
    length = len(text)
    while start < length and text[start].isspace():
        start += 1
    if start >= length:
        return "", start

    quote = text[start] if text[start] in {"'", '"'} else ""
    if quote:
        end = start + 1
        while end < length and text[end] != quote:
            end += 1
        token = text[start : min(end + 1, length)]
        return token, min(end + 1, length)

    depth = 0
    end = start
    while end < length:
        char = text[end]
        if char in "({[":
            depth += 1
        elif char in ")}]" and depth > 0:
            depth -= 1
        elif depth == 0 and (char.isspace() or char == ","):
            break
        end += 1
    return text[start:end], end


def _extract_script_target(line: str) -> str:
    for marker in SCRIPT_EXEC_MARKERS:
        offset = line.find(marker)
        if offset < 0:
            continue
        token, _ = _read_token(line, offset + len(marker))
        return _strip_wrapper_pairs(_normalize_value(token))
    return ""


def _extract_script_call_macro_text(line: str) -> str:
    for marker in SCRIPT_EXEC_MARKERS:
        offset = line.find(marker)
        if offset < 0:
            continue
        _, token_end = _read_token(line, offset + len(marker))
        remaining = line[token_end:].strip()
        if remaining.startswith(","):
            remaining = remaining[1:].strip()
        if not remaining:
            return ""
        payload, _ = _read_token(remaining, 0)
        return _strip_wrapper_pairs(_normalize_value(payload))
    return ""


def _strip_leading_macro_prefixes(line: str) -> str:
    remaining = line.lstrip()
    while remaining:
        if any(remaining.startswith(marker) for marker in SCRIPT_EXEC_MARKERS):
            return remaining
        if remaining.startswith("${"):
            end = remaining.find("}")
            if end < 0:
                return remaining
            remaining = remaining[end + 1 :].lstrip()
            continue
        if remaining.startswith("$("):
            end = remaining.find(")")
            if end < 0:
                return remaining
            remaining = remaining[end + 1 :].lstrip()
            continue
        break
    return remaining


def _extract_command_name(line: str) -> str:
    remaining = _strip_leading_macro_prefixes(line)
    for marker in SCRIPT_EXEC_MARKERS:
        if remaining.startswith(marker):
            return marker
    match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", remaining)
    return match.group(1) if match else ""


def _extract_module_script_name(target: str) -> str:
    cleaned = _strip_wrapper_pairs(_normalize_value(target))
    patterns = [
        r"(?:\$\{ecmccfg_DIR\}|\$\(ecmccfg_DIR\))(?P<name>[A-Za-z0-9_./-]+\.cmd)$",
        r"(?:\$\{ECMC_CONFIG_ROOT\}|\$\(ECMC_CONFIG_ROOT\))(?P<name>[A-Za-z0-9_./-]+\.cmd)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            return Path(match.group("name")).name
    return ""


def _extract_epics_env_assignment(line: str) -> Optional[Tuple[str, str]]:
    match = re.match(r'epicsEnvSet\(\s*"?([A-Za-z0-9_]+)"?\s*,\s*(.+)\)\s*$', line)
    if not match:
        return None
    name = match.group(1).strip()
    value = _strip_wrapper_pairs(_normalize_value(match.group(2).strip()))
    return name, value


def _extract_epics_env_unset(line: str) -> str:
    match = re.match(r'epicsEnvUnset\(\s*"?([A-Za-z0-9_]+)"?\s*\)\s*$', line)
    return match.group(1).strip() if match else ""


def _extract_dbloadrecords_call(line: str) -> Optional[Tuple[str, Dict[str, str]]]:
    match = re.match(r'dbLoadRecords\(\s*"([^"]+)"\s*,\s*"([^"]*)"\s*\)\s*$', line)
    if not match:
        return None
    db_file = _normalize_value(match.group(1).strip())
    payload = match.group(2).strip()
    pairs, _malformed = _parse_macro_payload(payload)
    return db_file, {key: value for key, value in pairs}


def _extract_ecmc_config_invocation(line: str) -> Optional[Tuple[str, str]]:
    stripped = _strip_inline_comment(line).strip()
    wrapper = _extract_command_name(stripped)
    if wrapper not in {"ecmcConfig", "ecmcConfigOrDie"}:
        return None

    remaining = _strip_leading_macro_prefixes(stripped)
    if not remaining.startswith(wrapper):
        return None

    token, _ = _read_token(remaining, len(wrapper))
    command_text = _strip_wrapper_pairs(_normalize_value(token))
    if not command_text:
        return None
    return wrapper, command_text


def _parse_macro_payload(payload: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    pairs: List[Tuple[str, str]] = []
    malformed: List[str] = []
    if not payload:
        return pairs, malformed

    for part in _split_top_level(payload):
        token = part.strip()
        if not token:
            continue
        if "=" not in token:
            malformed.append(token)
            continue
        key, value = token.split("=", 1)
        key = key.strip().upper()
        value = _normalize_value(value)
        if not key or not re.fullmatch(r"[A-Z0-9_]+", key):
            malformed.append(token)
            continue
        pairs.append((key, value))
    return pairs, malformed


def _validate_macro_value_pairs(
    source: Path,
    line: int,
    owner: str,
    payload_label: str,
    macro_pairs: List[Tuple[str, str]],
    macro_scope: Dict[str, str],
    target: Optional[Path] = None,
) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    for key, value in macro_pairs:
        expanded_value = _expand_text_macros(value, macro_scope)
        unresolved = sorted(_scan_file_macro_usage(expanded_value).required)
        if unresolved:
            issues.append(
                ValidationIssue(
                    severity="error",
                    source=source,
                    line=line,
                    message=(
                        "{} macro '{}' for '{}' expands to unresolved macro(s): {}"
                    ).format(payload_label, key, owner, ", ".join(unresolved)),
                    target=target,
                )
            )
    return issues


def _is_yaml_loader_script(module_script_name: str) -> bool:
    return module_script_name in {"loadYamlAxis.cmd", "loadYamlEnc.cmd", "loadYamlPlc.cmd"}


def _yaml_loader_schema_kind(module_script_name: str) -> str:
    mapping = {
        "loadYamlAxis.cmd": "axis",
        "loadYamlEnc.cmd": "encoder",
        "loadYamlPlc.cmd": "plc",
    }
    return mapping.get(module_script_name, "")


def _iter_macro_references(text: str) -> List[Tuple[str, bool]]:
    refs: List[Tuple[str, bool]] = []
    index = 0
    length = len(text)

    while index < length - 1:
        opener = text[index : index + 2]
        if opener not in {"${", "$("}:
            index += 1
            continue

        closer = "}" if opener == "${" else ")"
        depth = 1
        cursor = index + 2
        while cursor < length and depth > 0:
            token = text[cursor : cursor + 2]
            if token == opener:
                depth += 1
                cursor += 2
                continue
            if text[cursor] == closer:
                depth -= 1
                cursor += 1
                continue
            cursor += 1

        if depth != 0:
            index += 2
            continue

        body = text[index + 2 : cursor - 1]
        name_match = re.match(r"([A-Z0-9_]+)", body)
        if not name_match:
            index = cursor
            continue

        name = name_match.group(1).strip()
        has_default = False
        remainder = body[name_match.end() :]
        if remainder.startswith("="):
            has_default = True
            refs.extend(_iter_macro_references(remainder[1:]))

        refs.append((name, has_default))
        index = cursor

    return refs


@lru_cache(maxsize=512)
def _scan_file_macro_usage(text: str) -> FileMacroUsage:
    used: Set[str] = set()
    required: Set[str] = set()

    for raw_line in text.splitlines():
        line = _strip_inline_comment(raw_line)
        if not line.strip():
            continue
        for name, has_default in _iter_macro_references(line):
            used.add(name)
            if not has_default:
                required.add(name)
    return FileMacroUsage(used=used, required=required)


def _read_text_from_buffers(path: Path, buffer_lookup: Optional[Dict[Path, str]]) -> Optional[str]:
    resolved = path.resolve()
    if buffer_lookup and resolved in buffer_lookup:
        return buffer_lookup[resolved]
    if resolved.exists():
        return _read_text(resolved)
    return None


@lru_cache(maxsize=2048)
def _resolve_plc_include_reference_cached(
    include_name: str,
    current_dir_str: str,
    include_path_strs: Tuple[str, ...],
) -> Optional[str]:
    cleaned = _normalize_value(include_name)
    if not cleaned or "${" in cleaned or "$(" in cleaned:
        return None

    current_dir = Path(current_dir_str)
    include_paths = [Path(path_str) for path_str in include_path_strs]
    candidate = Path(cleaned)
    if candidate.is_absolute():
        return str(candidate.resolve())

    search_dirs = [current_dir.resolve(), *[path.resolve() for path in include_paths]]
    for directory in search_dirs:
        candidates = [directory / cleaned]
        if directory.name != "plc_lib":
            candidates.append(directory / "plc_lib" / cleaned)
        for resolved_candidate in candidates:
            resolved = resolved_candidate.resolve()
            if resolved.exists():
                return str(resolved)
        if "/" not in cleaned and "\\" not in cleaned:
            recursive_roots = [directory]
            if directory.name != "plc_lib":
                recursive_roots.append(directory / "plc_lib")
            for recursive_root in recursive_roots:
                if not recursive_root.exists() or not recursive_root.is_dir():
                    continue
                matches = sorted(recursive_root.rglob(cleaned))
                if matches:
                    return str(matches[0].resolve())

    return str((current_dir / cleaned).resolve())


def _resolve_plc_include_reference(include_name: str, current_dir: Path, include_paths: List[Path]) -> Optional[Path]:
    resolved = _resolve_plc_include_reference_cached(
        include_name,
        str(current_dir.resolve()),
        tuple(str(path.resolve()) for path in include_paths),
    )
    return Path(resolved) if resolved else None


def _freeze_buffer_lookup(buffer_lookup: Optional[Dict[Path, str]]) -> Tuple[Tuple[str, str], ...]:
    if not buffer_lookup:
        return ()
    return tuple(sorted((str(path.resolve()), text) for path, text in buffer_lookup.items()))


@lru_cache(maxsize=256)
def _scan_plc_tree_cached(
    plc_path_str: str,
    include_path_strs: Tuple[str, ...],
    macro_scope_items: Tuple[Tuple[str, str], ...],
    buffer_items: Tuple[Tuple[str, str], ...],
    active_stack_strs: Tuple[str, ...],
) -> Tuple[List[ExpandedTextLine], FileMacroUsage, FileMacroUsage, List[ValidationIssue]]:
    plc_path = Path(plc_path_str)
    include_paths = [Path(path_str) for path_str in include_path_strs]
    macro_scope = dict(macro_scope_items)
    buffer_lookup = {Path(path_str): text for path_str, text in buffer_items}
    active_stack = tuple(Path(path_str) for path_str in active_stack_strs)
    return _scan_plc_tree_impl(plc_path, include_paths, macro_scope, buffer_lookup, active_stack)


def _scan_plc_tree_impl(
    plc_path: Path,
    include_paths: List[Path],
    macro_scope: Dict[str, str],
    buffer_lookup: Optional[Dict[Path, str]],
    active_stack: Tuple[Path, ...] = (),
) -> Tuple[List[ExpandedTextLine], FileMacroUsage, FileMacroUsage, List[ValidationIssue]]:
    resolved = plc_path.resolve()
    if resolved in active_stack:
        return (
            [],
            FileMacroUsage(used=set(), required=set()),
            FileMacroUsage(used=set(), required=set()),
            [
                ValidationIssue(
                    severity="warning",
                    source=resolved,
                    line=1,
                    message=f"Recursive PLC include detected for {resolved.name}",
                    target=resolved,
                )
            ],
        )

    text = _read_text_from_buffers(resolved, buffer_lookup)
    if text is None:
        return (
            [],
            FileMacroUsage(used=set(), required=set()),
            FileMacroUsage(used=set(), required=set()),
            [
                ValidationIssue(
                    severity="error",
                    source=resolved,
                    line=1,
                    message=f"Cannot inspect PLC include because file is missing: {resolved.name}",
                    target=resolved,
                )
            ],
        )

    expanded_lines: List[ExpandedTextLine] = []
    raw_used: Set[str] = set()
    raw_required: Set[str] = set()
    unresolved_used: Set[str] = set()
    unresolved_required: Set[str] = set()
    issues: List[ValidationIssue] = []
    pending_substitute: Dict[str, str] = {}
    child_stack = (*active_stack, resolved)

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = _strip_inline_comment(raw_line)
        stripped = line.strip()
        if not stripped:
            continue

        substitute_match = re.match(r'substitute\s+"([^"]*)"\s*$', stripped)
        if substitute_match:
            substitute_pairs, malformed = _parse_macro_payload(substitute_match.group(1))
            pending_substitute = {key: value for key, value in substitute_pairs}
            for malformed_token in malformed:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=resolved,
                        line=line_no,
                        message=f"Malformed PLC substitute segment: {malformed_token}",
                        target=resolved,
                    )
                )
            continue

        include_match = re.match(r'include\s+"([^"]+)"\s*$', stripped)
        if include_match:
            include_target = _resolve_plc_include_reference(include_match.group(1), resolved.parent, include_paths)
            if include_target is None:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=resolved,
                        line=line_no,
                        message=f"Unable to resolve PLC include path: {include_match.group(1)}",
                    )
                )
            elif not include_target.exists():
                issues.append(
                    ValidationIssue(
                        severity="error",
                        source=resolved,
                        line=line_no,
                        message=f"Missing PLC include: {include_match.group(1)}",
                        target=include_target,
                    )
                )
            else:
                child_scope = dict(macro_scope)
                child_scope.update(pending_substitute)
                child_lines, child_raw_usage, child_unresolved_usage, child_issues = _scan_plc_tree_cached(
                    str(include_target.resolve()),
                    tuple(str(path.resolve()) for path in include_paths),
                    tuple(sorted(child_scope.items())),
                    _freeze_buffer_lookup(buffer_lookup),
                    tuple(str(path.resolve()) for path in child_stack),
                )
                expanded_lines.extend(child_lines)
                raw_used.update(child_raw_usage.used)
                raw_required.update(child_raw_usage.required)
                unresolved_used.update(child_unresolved_usage.used)
                unresolved_required.update(child_unresolved_usage.required)
                issues.extend(child_issues)
            pending_substitute = {}
            continue

        expanded_line = _expand_text_macros(raw_line, macro_scope)
        expanded_lines.append(ExpandedTextLine(source=resolved, line=line_no, text=expanded_line))
        raw_usage = _scan_file_macro_usage(raw_line)
        unresolved_usage = _scan_file_macro_usage(expanded_line)
        raw_used.update(raw_usage.used)
        raw_required.update(raw_usage.required)
        unresolved_used.update(unresolved_usage.used)
        unresolved_required.update(unresolved_usage.required)

    return (
        expanded_lines,
        FileMacroUsage(used=raw_used, required=raw_required),
        FileMacroUsage(used=unresolved_used, required=unresolved_required),
        issues,
    )


def _scan_plc_tree(
    plc_path: Path,
    include_paths: List[Path],
    macro_scope: Dict[str, str],
    buffer_lookup: Optional[Dict[Path, str]],
    active_stack: Tuple[Path, ...] = (),
) -> Tuple[List[ExpandedTextLine], FileMacroUsage, FileMacroUsage, List[ValidationIssue]]:
    return _scan_plc_tree_cached(
        str(plc_path.resolve()),
        tuple(str(path.resolve()) for path in include_paths),
        tuple(sorted(macro_scope.items())),
        _freeze_buffer_lookup(buffer_lookup),
        tuple(str(path.resolve()) for path in active_stack),
    )


def _entry_template_matches(entry_name: str, entry_template: str) -> bool:
    pattern = re.escape(entry_template)
    pattern = MACRO_REF_RE.sub(r"[A-Za-z0-9_:-]+", pattern)
    return bool(re.fullmatch(pattern, entry_name))


def _hardware_entry_exists(entry_name: str, hw_desc: str, inventory: RepositoryInventory) -> Tuple[bool, bool]:
    if entry_name in GENERIC_EC_ENTRY_NAMES:
        return True, True

    if hw_desc not in inventory.hardware_entries:
        return False, False

    entry_templates = inventory.hardware_entries[hw_desc]
    return any(_entry_template_matches(entry_name, template) for template in entry_templates), True


def _validate_expanded_ec_links(
    lines: List[ExpandedTextLine],
    current_master_id: int,
    slave_hw_desc_by_id: Dict[int, str],
    inventory: RepositoryInventory,
) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []

    for expanded_line in lines:
        line = _strip_inline_comment(expanded_line.text)
        if not line.strip():
            continue

        for match in EC_LINK_RE.finditer(line):
            master_id = int(match.group("master"))
            slave_id = int(match.group("slave"))
            entry_name = match.group("entry")

            if entry_name == "mm":
                continue

            if master_id != current_master_id:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=expanded_line.source,
                        line=expanded_line.line,
                        message=(
                            f"EtherCAT link 'ec{master_id}.s{slave_id}.{entry_name}' uses master {master_id}, "
                            f"but the active master is {current_master_id}"
                        ),
                        target=expanded_line.source,
                    )
                )
                continue

            hw_desc = slave_hw_desc_by_id.get(slave_id)
            if hw_desc is None:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        source=expanded_line.source,
                        line=expanded_line.line,
                        message=(
                            f"EtherCAT link 'ec{master_id}.s{slave_id}.{entry_name}' refers to slave {slave_id}, "
                            "but that slave was not added with addSlave.cmd or configureSlave.cmd before this load"
                        ),
                        target=expanded_line.source,
                    )
                )
                continue

            exists, known_hw = _hardware_entry_exists(entry_name, hw_desc, inventory)
            if not known_hw:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=expanded_line.source,
                        line=expanded_line.line,
                        message=(
                            f"Cannot validate EtherCAT entry '{entry_name}' for HW_DESC '{hw_desc}' because no "
                            "hardware entry inventory is available"
                        ),
                        target=expanded_line.source,
                    )
                )
            elif not exists:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        source=expanded_line.source,
                        line=expanded_line.line,
                        message=(
                            f"EtherCAT entry '{entry_name}' is not defined by HW_DESC '{hw_desc}' "
                            f"for slave {slave_id}"
                        ),
                        target=expanded_line.source,
                    )
                )

    return issues


def _component_validation_context(
    expanded_key_map: Dict[str, str],
    env_values: Dict[str, str],
    slave_hw_desc_by_id: Dict[int, str],
    inventory: RepositoryInventory,
) -> Dict[str, object]:
    component_slave_id = _parse_int_value(expanded_key_map.get("COMP_S_ID", env_values.get("ECMC_EC_SLAVE_NUM", "")))
    slave_hw_desc = slave_hw_desc_by_id.get(component_slave_id, "") if component_slave_id is not None else ""
    explicit_ec_comp_type = _normalize_value(expanded_key_map.get("EC_COMP_TYPE", env_values.get("ECMC_EC_COMP_TYPE", ""))) or ""
    fallback_hw_type = _normalize_value(env_values.get("ECMC_EC_HWTYPE", "")) or ""
    if fallback_hw_type:
        fallback_hw_type = inventory.hardware_component_types.get(fallback_hw_type, fallback_hw_type)
    expected_ec_comp_type = inventory.hardware_component_types.get(slave_hw_desc, slave_hw_desc) if slave_hw_desc else ""
    resolved_ec_comp_type = explicit_ec_comp_type or expected_ec_comp_type or fallback_hw_type
    support_map = inventory.component_support.get(resolved_ec_comp_type, {}) if resolved_ec_comp_type else {}
    return {
        "component_slave_id": component_slave_id,
        "slave_hw_desc": slave_hw_desc,
        "explicit_ec_comp_type": explicit_ec_comp_type,
        "expected_ec_comp_type": expected_ec_comp_type,
        "resolved_ec_comp_type": resolved_ec_comp_type,
        "support_map": support_map,
    }


@lru_cache(maxsize=512)
def _parse_simple_yaml_paths(text: str) -> List[ParsedMappingLine]:
    entries: List[ParsedMappingLine] = []
    stack: List[Tuple[int, str]] = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = _strip_inline_comment(raw_line)
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if stripped.startswith("- "):
            continue
        if ":" not in stripped:
            continue

        key, remainder = stripped.split(":", 1)
        key = key.strip().strip("'\"")
        if not key:
            continue

        while stack and indent <= stack[-1][0]:
            stack.pop()

        path_parts = [item[1] for item in stack] + [key]
        path = ".".join(path_parts)
        value = remainder.strip() or None
        entries.append(ParsedMappingLine(path=path, value=value, line=line_no))

        if value is None:
            stack.append((indent, key))

    return entries


def _schema_key_type_matches(value: str, declared_types: str) -> bool:
    if "${" in value or "$(" in value or "{{" in value:
        return True

    options = {item.strip().lower() for item in declared_types.split() if item.strip()}
    lowered = _normalize_value(value).strip().lower()
    if "string" in options:
        return True
    if "boolean" in options and lowered in {"true", "false", "yes", "no", "0", "1"}:
        return True
    if "integer" in options and re.fullmatch(r"[-+]?\d+", value.strip()):
        return True
    if "float" in options and re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", value.strip()):
        return True
    return not options


def _get_schema_selector_default(schema: Dict[str, object], selector_path: str) -> Optional[str]:
    for schema_name, schema_info in schema.items():
        if not isinstance(schema_info, dict):
            continue
        schema_map = schema_info.get("schema")
        if not isinstance(schema_map, dict):
            continue
        selector_info = schema_map.get(selector_path)
        if isinstance(selector_info, dict) and "default" in selector_info:
            return str(selector_info["default"])
    return None


def _normalize_schema_selector_value(selector_path: str, value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip("'\" ").lower()
    if selector_path == "axis.type":
        compact = re.sub(r"[\s_]+", "", normalized)
        aliases = {
            "debug": "0",
            "real": "1",
            "joint": "1",
            "physical": "1",
            "motor": "1",
            "endeffector": "2",
            "virtual": "2",
        }
        return aliases.get(compact, compact)
    return normalized


def _select_grand_schema_variant(
    schema_kind: str,
    parsed_entries: List[ParsedMappingLine],
    ecb_schema: Dict[str, object],
) -> Dict[str, List[str]]:
    grand_schema = ecb_schema.get("grandSchema", {})
    kind_entries = grand_schema.get(schema_kind, {}) if isinstance(grand_schema, dict) else {}
    if not isinstance(kind_entries, dict):
        return {"required": [], "optional": []}

    values = {entry.path: entry.value for entry in parsed_entries if entry.value is not None}
    if len(kind_entries) == 1:
        only_value = next(iter(kind_entries.values()))
        if isinstance(only_value, dict):
            return {
                "required": str(only_value.get("required", "")).split(),
                "optional": str(only_value.get("optional", "")).split(),
            }
        return {"required": [], "optional": []}

    for selector, section_data in kind_entries.items():
        if not isinstance(section_data, dict) or "=" not in selector:
            continue
        selector_path, expected_value = selector.split("=", 1)
        actual_value = values.get(selector_path)
        if actual_value is None:
            actual_value = _get_schema_selector_default(ecb_schema, selector_path)
        normalized_actual = _normalize_schema_selector_value(selector_path, actual_value)
        normalized_expected = _normalize_schema_selector_value(selector_path, expected_value)
        if normalized_actual is not None and normalized_actual == normalized_expected:
            return {
                "required": str(section_data.get("required", "")).split(),
                "optional": str(section_data.get("optional", "")).split(),
            }
    return {"required": [], "optional": []}


def _validate_ecb_yaml(
    yaml_path: Path,
    yaml_text: str,
    schema_kind: str,
    ecb_schema: Optional[Dict[str, object]],
) -> List[ValidationIssue]:
    if ecb_schema is None:
        return []

    parsed_entries = _parse_simple_yaml_paths(yaml_text)
    if not parsed_entries:
        return [
            ValidationIssue(
                severity="warning",
                source=yaml_path,
                line=1,
                message=f"Unable to parse YAML structure for ECB schema validation ({schema_kind})",
                target=yaml_path,
            )
        ]

    active = _select_grand_schema_variant(schema_kind, parsed_entries, ecb_schema)
    schema_names = active["required"] + active["optional"]
    schema_defs: Dict[str, Dict[str, object]] = {}
    allow_any_prefixes: Set[str] = set()
    required_keys: Dict[str, Tuple[str, str]] = {}
    required_identifiers: Dict[str, str] = {}

    for schema_name in schema_names:
        schema_info = ecb_schema.get(schema_name)
        if not isinstance(schema_info, dict):
            continue
        identifier = str(schema_info.get("identifier", "")).strip()
        if identifier:
            if schema_name in active["required"]:
                required_identifiers[identifier] = schema_name
        if schema_info.get("allowAnySubkey") and identifier:
            allow_any_prefixes.add(identifier)
        schema_map = schema_info.get("schema")
        if not isinstance(schema_map, dict):
            continue
        for key_path, key_info in schema_map.items():
            if not isinstance(key_info, dict):
                continue
            schema_defs[str(key_path)] = key_info
            if key_info.get("required"):
                required_keys[str(key_path)] = (schema_name, identifier)

    issues: List[ValidationIssue] = []
    line_by_path = {entry.path: entry.line for entry in parsed_entries}
    value_by_path = {entry.path: entry.value for entry in parsed_entries if entry.value is not None}
    top_level_keys = {entry.path for entry in parsed_entries if "." not in entry.path}

    for identifier, schema_name in required_identifiers.items():
        if identifier not in top_level_keys:
            issues.append(
                ValidationIssue(
                    severity="error",
                    source=yaml_path,
                    line=1,
                    message=f"Missing required YAML section '{identifier}' for {schema_kind} ({schema_name})",
                    target=yaml_path,
                )
            )

    for required_key, (schema_name, identifier) in required_keys.items():
        identifier_present = any(
            existing_path == identifier or existing_path.startswith(f"{identifier}.")
            for existing_path in line_by_path
        )
        if identifier_present and required_key not in value_by_path:
            issues.append(
                ValidationIssue(
                    severity="error",
                    source=yaml_path,
                    line=line_by_path.get(required_key.rsplit(".", 1)[0], 1),
                    message=f"Missing required YAML key '{required_key}' for {schema_kind} ({schema_name})",
                    target=yaml_path,
                )
            )

    for entry in parsed_entries:
        if entry.value is None:
            continue
        exact = schema_defs.get(entry.path)
        if exact is None:
            if not any(entry.path == prefix or entry.path.startswith(f"{prefix}.") for prefix in allow_any_prefixes):
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=yaml_path,
                        line=entry.line,
                        message=f"YAML key '{entry.path}' is not defined in ECB schema '{schema_kind}'",
                        target=yaml_path,
                    )
                )
            continue

        declared_types = str(exact.get("type", "")).strip()
        if declared_types and not _schema_key_type_matches(entry.value, declared_types):
            issues.append(
                ValidationIssue(
                    severity="warning",
                    source=yaml_path,
                    line=entry.line,
                    message=f"YAML value for '{entry.path}' does not match ECB schema type '{declared_types}'",
                    target=yaml_path,
                )
            )

    # Check only explicit numeric literals. Macro expressions and omitted
    # values may depend on the hardware profile or startup environment.
    numbers = {}
    for key, value in value_by_path.items():
        if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", value.strip()):
            numbers[key] = float(value)
    def warn(key, message):
        issues.append(ValidationIssue(severity="warning", source=yaml_path,
                                      line=line_by_path[key], message=message, target=yaml_path))
    for key in ("drive.denominator", "encoder.denominator"):
        if numbers.get(key) == 0:
            warn(key, f"{key} is zero; scaling is undefined")
    for low, high in (("softlimits.backward", "softlimits.forward"),
                      ("controller.limits.minOutput", "controller.limits.maxOutput"),
                      ("controller.limits.minIntegral", "controller.limits.maxIntegral")):
        if low in numbers and high in numbers and numbers[low] > numbers[high]:
            warn(low, f"{low} exceeds {high}; check limit ordering")
    return issues


def _scan_known_commands(ecmccfg_root: Path) -> Set[str]:
    known = set(KNOWN_IOCSH_COMMANDS) | set(SCRIPT_EXEC_MARKERS)
    candidate_files: List[Path] = []

    startup_cmd = ecmccfg_root / "startup.cmd"
    if startup_cmd.exists():
        candidate_files.append(startup_cmd)

    for rel_dir in ("scripts", "general", "motion", "naming", "hardware", "examples"):
        base = ecmccfg_root / rel_dir
        if not base.exists():
            continue
        candidate_files.extend(sorted(base.rglob("*.cmd")))
        candidate_files.extend(sorted(base.rglob("*.script")))

    for candidate in candidate_files:
        try:
            text = _read_text(candidate)
        except Exception:
            continue
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(COMMENT_PREFIXES):
                continue
            line = _strip_inline_comment(raw_line)
            if not line.strip():
                continue
            command_name = _extract_command_name(line)
            if command_name:
                known.add(command_name)

    return known


def _looks_like_local_path(value: str) -> bool:
    if not value or "${" in value or "$(" in value:
        return False
    if value.startswith("-"):
        return False
    if value.startswith(("./", "../", "/")):
        return True
    if "/" in value:
        return True
    suffix = Path(value).suffix.lower()
    return suffix in PATH_SUFFIXES


def _resolve_reference(value: str, base_dir: Path) -> Optional[Path]:
    cleaned = _normalize_value(value)
    if not _looks_like_local_path(cleaned):
        return None
    path = Path(cleaned)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _resolve_inc_paths(value: str, base_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for chunk in value.split(":"):
        candidate = chunk.strip()
        if not candidate or candidate == ".":
            paths.append(base_dir.resolve())
            continue
        resolved = _resolve_reference(candidate, base_dir)
        if resolved is not None:
            paths.append(resolved)
    return paths


def _extract_plc_symbol_inventory(lines: List[ExpandedTextLine]) -> Dict[str, Set[str]]:
    inventory = {"static": set(), "global": set()}
    in_var_block = False
    for expanded_line in lines:
        text = expanded_line.text.split("#", 1)[0]
        text = text.split("//", 1)[0].strip()
        if not text:
            continue
        upper_text = text.upper()
        if upper_text == "VAR":
            in_var_block = True
            continue
        if upper_text == "END_VAR":
            in_var_block = False
            continue
        if in_var_block:
            declaration_match = PLC_VAR_DECL_RE.match(text)
            if declaration_match:
                inventory[declaration_match.group("scope")].add(declaration_match.group("name"))
                continue
        for match in PLC_SYMBOL_RE.finditer(text):
            inventory[match.group("scope")].add(match.group("name"))
    return inventory


def _parse_plc_asyn_name(asyn_name: str) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    plc_match = re.search(r"\bplcs\.plc(?P<plc>\d+)\.(?P<scope>static|global)\.(?P<name>[A-Za-z_][A-Za-z0-9_]*)\b", asyn_name)
    if plc_match:
        return _parse_int_value(plc_match.group("plc")), plc_match.group("scope"), plc_match.group("name")
    global_match = re.search(r"\bplcs\.(?P<scope>global)\.(?P<name>[A-Za-z_][A-Za-z0-9_]*)\b", asyn_name)
    if global_match:
        return None, global_match.group("scope"), global_match.group("name")
    return None, None, None


def _is_project_script(path: Path) -> bool:
    return path.suffix.lower() in SCRIPT_EXTENSIONS


def _is_internal_helper_script(path: Path, inventory: RepositoryInventory) -> bool:
    if inventory.ecmccfg_root is None:
        return False
    try:
        resolved = path.resolve()
        scripts_root = (inventory.ecmccfg_root.resolve() / "scripts").resolve()
        if scripts_root not in resolved.parents:
            return False
    except Exception:
        return False
    return resolved.name in inventory.module_scripts


@lru_cache(maxsize=2048)
def _read_text_cached(resolved_path: str, mtime_ns: int, size: int) -> str:
    return Path(resolved_path).read_text(encoding="utf-8", errors="ignore")


def _read_text(path: Path) -> str:
    resolved = path.resolve()
    stat_result = resolved.stat()
    return _read_text_cached(str(resolved), stat_result.st_mtime_ns, stat_result.st_size)


def _validate_single_file(
    path: Path,
    text: str,
    inventory: RepositoryInventory,
    buffer_lookup: Optional[Dict[Path, str]],
) -> Tuple[List[ValidationIssue], List[FileReference], List[Path]]:
    issues: List[ValidationIssue] = []
    references: List[FileReference] = []
    nested_scripts: List[Path] = []
    base_dir = path.parent
    env_values: Dict[str, str] = {}
    if inventory.ecmccfg_root is not None:
        config_root = inventory.ecmccfg_root.resolve() / "scripts"
        if not config_root.exists():
            config_root = inventory.ecmccfg_root.resolve()
        root_str = str(config_root)
        if not root_str.endswith("/"):
            root_str = f"{root_str}/"
        env_values["ecmccfg_DIR"] = root_str
        env_values["ECMC_CONFIG_ROOT"] = root_str
    current_master_id = 0
    next_slave_id = 0
    slave_hw_desc_by_id: Dict[int, str] = {}
    plc_symbols_by_id: Dict[int, Dict[str, Set[str]]] = {}
    plc_file_by_id: Dict[int, Path] = {}
    plc_global_symbols: Set[str] = set()

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(COMMENT_PREFIXES):
            continue

        line = _strip_inline_comment(raw_line)
        if not line.strip():
            continue

        command_name = _extract_command_name(line)
        if command_name and command_name not in inventory.known_commands:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    source=path,
                    line=line_no,
                    message=f"Command '{command_name}' is not recognized as a valid startup command",
                )
            )

        if command_name == "require":
            for key, value in _parse_require_macro_pairs(line):
                expanded_value = _expand_text_macros(value, env_values)
                env_values[key] = expanded_value
                if key == "MASTER_ID":
                    master_id = _parse_int_value(expanded_value)
                    if master_id is not None:
                        current_master_id = master_id
                        env_values["MASTER_ID"] = str(master_id)
                        env_values["ECMC_EC_MASTER_ID"] = str(master_id)

        env_assignment = _extract_epics_env_assignment(line)
        if env_assignment is not None:
            env_name, env_value = env_assignment
            expanded_env_value = _expand_text_macros(env_value, env_values)
            env_values[env_name] = expanded_env_value
            numeric_env_value = _parse_int_value(expanded_env_value)
            if env_name in {"MASTER_ID", "ECMC_EC_MASTER_ID"} and numeric_env_value is not None:
                current_master_id = numeric_env_value
                env_values["MASTER_ID"] = str(numeric_env_value)
                env_values["ECMC_EC_MASTER_ID"] = str(numeric_env_value)
            elif env_name == "SLAVE_ID" and numeric_env_value is not None:
                next_slave_id = numeric_env_value

        unset_name = _extract_epics_env_unset(line)
        if unset_name:
            env_values.pop(unset_name, None)

        command_target = _extract_script_target(line)
        module_script_name = _extract_module_script_name(command_target)
        macro_payload = _extract_script_call_macro_text(line)
        payload_pairs, malformed_macros = _parse_macro_payload(macro_payload)
        if malformed_macros and module_script_name:
            for malformed in malformed_macros:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=path,
                        line=line_no,
                        message=f"Malformed macro segment for '{module_script_name}': {malformed}",
                    )
                )

        key_values = payload_pairs if macro_payload else _iter_key_values(line)
        key_map = {key: value for key, value in key_values if value}
        expanded_key_map = {key: _expand_text_macros(value, env_values) for key, value in key_map.items()}

        if module_script_name == "addMaster.cmd":
            master_id = _parse_int_value(expanded_key_map.get("MASTER_ID", env_values.get("MASTER_ID", "0")))
            if master_id is not None:
                current_master_id = master_id
                env_values["MASTER_ID"] = str(master_id)
                env_values["ECMC_EC_MASTER_ID"] = str(master_id)

        hw_desc = expanded_key_map.get("HW_DESC", env_values.get("HW_DESC", ""))
        if module_script_name in {"addSlave.cmd", "configureSlave.cmd"}:
            requested_slave_id = expanded_key_map.get("SLAVE_ID", env_values.get("SLAVE_ID", str(next_slave_id)))
            assigned_slave_id = _parse_int_value(requested_slave_id)
            if assigned_slave_id is None:
                assigned_slave_id = next_slave_id
            next_slave_id = assigned_slave_id + 1
            env_values["ECMC_EC_SLAVE_NUM"] = str(assigned_slave_id)
            env_values["SLAVE_ID"] = str(next_slave_id)
            if hw_desc:
                env_values["HW_DESC"] = hw_desc
                slave_hw_desc_by_id[assigned_slave_id] = hw_desc

        if hw_desc and "${" not in hw_desc and "$(" not in hw_desc and hw_desc not in inventory.hardware_descs:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    source=path,
                    line=line_no,
                    message=f"HW_DESC '{hw_desc}' was not found in hardware/",
                )
            )

        for key, value in key_values:
            expanded_value = _expand_text_macros(value, env_values)
            if key == "FILE" or key == "LOCAL_CONFIG":
                resolved = _resolve_reference(expanded_value, base_dir)
                if resolved is None:
                    continue
                exists = resolved.exists()
                references.append(FileReference(path, resolved, key.lower(), line_no, exists))
                if not exists:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=path,
                            line=line_no,
                            message=f"Missing {key.lower()} reference: {expanded_value}",
                            target=resolved,
                        )
                    )
                elif _is_project_script(resolved):
                    nested_scripts.append(resolved)
            elif key == "CONFIG":
                resolved = _resolve_reference(expanded_value, base_dir)
                if resolved is not None:
                    exists = resolved.exists()
                    references.append(FileReference(path, resolved, "config", line_no, exists))
                    if not exists:
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                source=path,
                                line=line_no,
                                message=f"Missing config reference: {expanded_value}",
                                target=resolved,
                            )
                        )
                    elif _is_project_script(resolved):
                        nested_scripts.append(resolved)
                    continue

                if (
                    hw_desc
                    and "${" not in hw_desc
                    and "$(" not in hw_desc
                    and "${" not in expanded_value
                    and "$(" not in expanded_value
                ):
                    config_name = f"ecmc{hw_desc}{expanded_value}.cmd"
                    config_matches = inventory.hardware_configs.get(config_name, [])
                    config_target = config_matches[0] if config_matches else Path(config_name)
                    exists = bool(config_matches)
                    references.append(FileReference(path, config_target, "hardware-config", line_no, exists))
                    if not exists:
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                source=path,
                                line=line_no,
                                message=f"Missing hardware config '{config_name}' in hardware/",
                                target=config_target,
                            )
                        )
            elif key == "INC":
                for inc_path in _resolve_inc_paths(expanded_value, base_dir):
                    exists = inc_path.exists()
                    references.append(FileReference(path, inc_path, "include-path", line_no, exists))
                    if not exists:
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                source=path,
                                line=line_no,
                                message=f"Missing include path: {inc_path}",
                                target=inc_path,
                            )
                        )

        yaml_macro_usage: Optional[FileMacroUsage] = None
        yaml_target = None
        if module_script_name and _is_yaml_loader_script(module_script_name):
            file_value = expanded_key_map.get("FILE", "")
            yaml_target = _resolve_reference(file_value, base_dir) if file_value else None
            if yaml_target is not None:
                yaml_text = _read_text_from_buffers(yaml_target, buffer_lookup)
                if yaml_text is not None:
                    yaml_macro_usage = _scan_file_macro_usage(yaml_text)
                    schema_kind = _yaml_loader_schema_kind(module_script_name)
                    if schema_kind:
                        issues.extend(_validate_ecb_yaml(yaml_target, yaml_text, schema_kind, inventory.ecb_schema))
                    yaml_scope = dict(env_values)
                    yaml_scope.update(expanded_key_map)
                    expanded_yaml_text = _expand_text_macros(yaml_text, yaml_scope)
                    yaml_lines = [
                        ExpandedTextLine(source=yaml_target, line=index, text=expanded_line)
                        for index, expanded_line in enumerate(expanded_yaml_text.splitlines(), start=1)
                    ]
                    issues.extend(
                        _validate_expanded_ec_links(yaml_lines, current_master_id, slave_hw_desc_by_id, inventory)
                    )
                else:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=path,
                            line=line_no,
                            message=f"Cannot inspect YAML macros because file is missing: {file_value}",
                            target=yaml_target,
                        )
                    )

        plc_raw_macro_usage: Optional[FileMacroUsage] = None
        plc_unresolved_macro_usage: Optional[FileMacroUsage] = None
        plc_target = None
        plc_macro_pairs: List[Tuple[str, str]] = []
        current_plc_id = None
        if module_script_name == "loadPLCFile.cmd":
            file_value = expanded_key_map.get("FILE", "")
            plc_target = _resolve_reference(file_value, base_dir) if file_value else None
            plc_payload = expanded_key_map.get("PLC_MACROS", "")
            current_plc_id = _parse_int_value(_normalize_value(expanded_key_map.get("PLC_ID", env_values.get("ECMC_PLC_ID", "0"))) or "0")
            if plc_payload:
                plc_macro_pairs, malformed_plc_macros = _parse_macro_payload(plc_payload)
                for malformed in malformed_plc_macros:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            source=path,
                            line=line_no,
                            message=f"Malformed PLC_MACROS segment for 'loadPLCFile.cmd': {malformed}",
                            target=plc_target,
                        )
                    )
                plc_macro_scope = dict(env_values)
                plc_macro_scope.update(expanded_key_map)
                issues.extend(
                    _validate_macro_value_pairs(
                        source=path,
                        line=line_no,
                        owner="loadPLCFile.cmd",
                        payload_label="PLC",
                        macro_pairs=plc_macro_pairs,
                        macro_scope=plc_macro_scope,
                        target=plc_target,
                    )
                )
            if plc_target is not None:
                if _read_text_from_buffers(plc_target, buffer_lookup) is None:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=path,
                            line=line_no,
                            message=f"Cannot inspect PLC macros because file is missing: {file_value}",
                            target=plc_target,
                        )
                    )
                else:
                    plc_scope = dict(env_values)
                    plc_scope.update({key: value for key, value in plc_macro_pairs})
                    plc_id = _normalize_value(expanded_key_map.get("PLC_ID", env_values.get("ECMC_PLC_ID", "0"))) or "0"
                    plc_scope["SELF_ID"] = plc_id
                    plc_scope["SELF"] = f"plc{plc_id}"
                    plc_scope["M_ID"] = str(current_master_id)
                    plc_scope["M"] = f"ec{current_master_id}"
                    plc_include_paths = _resolve_inc_paths(expanded_key_map.get("INC", ""), base_dir)
                    if not plc_include_paths:
                        plc_include_paths = [plc_target.parent.resolve()]
                    plc_lines, plc_raw_macro_usage, plc_unresolved_macro_usage, plc_tree_issues = _scan_plc_tree(
                        plc_target,
                        plc_include_paths,
                        plc_scope,
                        buffer_lookup,
                    )
                    if current_plc_id is not None:
                        plc_symbols_by_id[current_plc_id] = _extract_plc_symbol_inventory(plc_lines)
                        plc_file_by_id[current_plc_id] = plc_target
                        plc_global_symbols |= plc_symbols_by_id[current_plc_id]["global"]
                    issues.extend(plc_tree_issues)
                    issues.extend(
                        _validate_expanded_ec_links(plc_lines, current_master_id, slave_hw_desc_by_id, inventory)
                    )

        if module_script_name == "applyComponent.cmd" and (
            inventory.component_definitions or inventory.component_support
        ):
            component_name = expanded_key_map.get("COMP", "").strip()
            component_context = _component_validation_context(expanded_key_map, env_values, slave_hw_desc_by_id, inventory)
            component_slave_id = component_context["component_slave_id"]
            slave_hw_desc = str(component_context["slave_hw_desc"])
            explicit_ec_comp_type = str(component_context["explicit_ec_comp_type"])
            expected_ec_comp_type = str(component_context["expected_ec_comp_type"])
            resolved_ec_comp_type = str(component_context["resolved_ec_comp_type"])
            support_map = dict(component_context["support_map"])
            definition = inventory.component_definitions.get(component_name) if component_name else None

            if component_name and inventory.component_definitions and definition is None:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        source=path,
                        line=line_no,
                        message=f"Component '{component_name}' was not found in ecmccomp",
                    )
                )

            if (
                component_slave_id is not None
                and component_slave_id not in slave_hw_desc_by_id
                and not explicit_ec_comp_type
            ):
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=path,
                        line=line_no,
                        message=(
                            "Cannot verify component support because slave {} has not been added with "
                            "addSlave.cmd or configureSlave.cmd before this component"
                        ).format(component_slave_id),
                    )
                )

            if explicit_ec_comp_type and expected_ec_comp_type and explicit_ec_comp_type != expected_ec_comp_type:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=path,
                        line=line_no,
                        message=(
                            "EC_COMP_TYPE '{}' does not match slave {} HW_DESC '{}' "
                            "(expected '{}')"
                        ).format(
                            explicit_ec_comp_type,
                            component_slave_id if component_slave_id is not None else "?",
                            slave_hw_desc or "<unknown>",
                            expected_ec_comp_type,
                        ),
                    )
                )

            if resolved_ec_comp_type and inventory.component_support and not support_map:
                slave_details = []
                if component_slave_id is not None:
                    slave_details.append(f"slave {component_slave_id}")
                if slave_hw_desc:
                    slave_details.append(f"HW_DESC '{slave_hw_desc}'")
                suffix = " for {}".format(", ".join(slave_details)) if slave_details else ""
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=path,
                        line=line_no,
                        message=(
                            "No component support was found in ecmccomp for EC_COMP_TYPE '{}'{}"
                        ).format(resolved_ec_comp_type, suffix),
                    )
                )

            if definition is not None and support_map and definition.comp_type not in support_map:
                slave_details = []
                if component_slave_id is not None:
                    slave_details.append(f"slave {component_slave_id}")
                if slave_hw_desc:
                    slave_details.append(f"HW_DESC '{slave_hw_desc}'")
                suffix = " ({})".format(", ".join(slave_details)) if slave_details else ""
                issues.append(
                    ValidationIssue(
                        severity="error",
                        source=path,
                        line=line_no,
                        message=(
                            "Component '{}' of type '{}' is not supported by EC_COMP_TYPE '{}'{}"
                        ).format(
                            component_name,
                            definition.comp_type,
                            resolved_ec_comp_type or "<unset>",
                            suffix,
                        ),
                    )
                )

            support = support_map.get(definition.comp_type) if definition is not None and support_map else None
            macros_payload = expanded_key_map.get("MACROS", "").strip()
            if definition is not None and macros_payload:
                macro_pairs, malformed_component_macros = _parse_macro_payload(macros_payload)
                for malformed in malformed_component_macros:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            source=path,
                            line=line_no,
                            message=f"Malformed MACROS segment for 'applyComponent.cmd': {malformed}",
                        )
                    )
                component_macro_scope = dict(env_values)
                component_macro_scope.update(expanded_key_map)
                issues.extend(
                    _validate_macro_value_pairs(
                        source=path,
                        line=line_no,
                        owner="applyComponent.cmd",
                        payload_label="Component",
                        macro_pairs=macro_pairs,
                        macro_scope=component_macro_scope,
                    )
                )
                allowed_macros = support.supported_macros if support is not None else set()
                invalid_macros = sorted(key for key, _value in macro_pairs if allowed_macros and key not in allowed_macros)
                if invalid_macros:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=path,
                            line=line_no,
                            message=(
                                "Component macros {} are not supported for '{}' on EC_COMP_TYPE '{}'"
                            ).format(
                                ", ".join(invalid_macros),
                                component_name,
                                resolved_ec_comp_type or "<unset>",
                            ),
                        )
                    )
            ch_id_value = expanded_key_map.get("CH_ID", "").strip()
            if ch_id_value and "${" not in ch_id_value and "$(" not in ch_id_value:
                parsed_ch_id = _parse_int_value(ch_id_value)
                if parsed_ch_id is None:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=path,
                            line=line_no,
                            message="CH_ID '{}' is not a valid integer for 'applyComponent.cmd'".format(ch_id_value),
                        )
                    )
                elif parsed_ch_id < 1:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=path,
                            line=line_no,
                            message="CH_ID {} is out of range for 'applyComponent.cmd' (minimum is 1)".format(parsed_ch_id),
                        )
                    )
                elif support is not None and support.channel_count is not None and parsed_ch_id > support.channel_count:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=path,
                            line=line_no,
                            message=(
                                "CH_ID {} is out of range for component '{}' on EC_COMP_TYPE '{}' "
                                "(supports channels 1..{})"
                            ).format(
                                parsed_ch_id,
                                component_name,
                                resolved_ec_comp_type or "<unset>",
                                support.channel_count,
                            ),
                        )
                    )

        if module_script_name == "configureAxis.cmd":
            cfg_macros_payload = expanded_key_map.get("CFG_MACROS", "").strip()
            if cfg_macros_payload:
                cfg_macro_pairs, malformed_cfg_macros = _parse_macro_payload(cfg_macros_payload)
                for malformed in malformed_cfg_macros:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            source=path,
                            line=line_no,
                            message=f"Malformed CFG_MACROS segment for 'configureAxis.cmd': {malformed}",
                        )
                    )
                cfg_macro_scope = dict(env_values)
                cfg_macro_scope.update(expanded_key_map)
                issues.extend(
                    _validate_macro_value_pairs(
                        source=path,
                        line=line_no,
                        owner="configureAxis.cmd",
                        payload_label="CFG",
                        macro_pairs=cfg_macro_pairs,
                        macro_scope=cfg_macro_scope,
                    )
                )

        if module_script_name == "loadSubstConfig.cmd":
            subst_macros_payload = expanded_key_map.get("MACROS", "").strip()
            if subst_macros_payload:
                subst_macro_pairs, malformed_subst_macros = _parse_macro_payload(subst_macros_payload)
                for malformed in malformed_subst_macros:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            source=path,
                            line=line_no,
                            message=f"Malformed MACROS segment for 'loadSubstConfig.cmd': {malformed}",
                        )
                    )
                subst_macro_scope = dict(env_values)
                subst_macro_scope.update(expanded_key_map)
                issues.extend(
                    _validate_macro_value_pairs(
                        source=path,
                        line=line_no,
                        owner="loadSubstConfig.cmd",
                        payload_label="Substitution",
                        macro_pairs=subst_macro_pairs,
                        macro_scope=subst_macro_scope,
                    )
                )

        if module_script_name == "pvtControllerConfig.cmd":
            trigger_entry = expanded_key_map.get("TRG_EC_ENTRY", "").strip()
            if trigger_entry:
                issues.extend(
                    _validate_expanded_ec_links(
                        [ExpandedTextLine(source=path, line=line_no, text=trigger_entry)],
                        current_master_id,
                        slave_hw_desc_by_id,
                        inventory,
                    )
                )
            trigger_duration = expanded_key_map.get("TRG_DUR_S", "").strip()
            if (
                trigger_duration
                and "${" not in trigger_duration
                and "$(" not in trigger_duration
                and _parse_float_value(trigger_duration) is None
            ):
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=path,
                        line=line_no,
                        message="TRG_DUR_S '{}' is not a valid numeric value for 'pvtControllerConfig.cmd'".format(
                            trigger_duration
                        ),
                    )
                )

        if module_script_name == "loadLUTFile.cmd":
            lut_id_value = expanded_key_map.get("LUT_ID", "").strip()
            if (
                lut_id_value
                and "${" not in lut_id_value
                and "$(" not in lut_id_value
                and _parse_int_value(lut_id_value) is None
            ):
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=path,
                        line=line_no,
                        message="LUT_ID '{}' is not a valid integer for 'loadLUTFile.cmd'".format(lut_id_value),
                    )
                )

        if module_script_name:
            module_matches = inventory.module_scripts.get(module_script_name, [])
            if not module_matches:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        source=path,
                        line=line_no,
                        message=f"Script '{module_script_name}' was not found in scripts/",
                        target=Path(module_script_name),
                    )
                )
            else:
                macro_spec = inventory.module_macro_specs.get(module_script_name, MacroSpec(set(), set()))
                command_macro_usage = inventory.module_macro_usage.get(module_script_name, FileMacroUsage(set(), set()))
                command_defined_keys = set(macro_spec.allowed) | command_macro_usage.used
                passed_keys = {key for key, _value in payload_pairs}
                yaml_used_keys = yaml_macro_usage.used if yaml_macro_usage is not None else set()
                yaml_required_keys = yaml_macro_usage.required if yaml_macro_usage is not None else set()

                allowed_keys = set(command_defined_keys)
                if _is_yaml_loader_script(module_script_name):
                    allowed_keys |= yaml_used_keys

                if not _is_yaml_loader_script(module_script_name):
                    for unknown_key in sorted(passed_keys - allowed_keys):
                        if allowed_keys:
                            issues.append(
                                ValidationIssue(
                                    severity="warning",
                                    source=path,
                                    line=line_no,
                                    message=f"Macro '{unknown_key}' is not defined for '{module_script_name}'",
                                )
                            )
                for missing_key in sorted(macro_spec.required - passed_keys):
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=path,
                            line=line_no,
                            message=f"Missing required macro '{missing_key}' for '{module_script_name}'",
                        )
                    )
                if _is_yaml_loader_script(module_script_name) and yaml_macro_usage is not None:
                    defined_keys = passed_keys | set(env_values.keys())
                    for missing_key in sorted(yaml_required_keys - defined_keys):
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                source=path,
                                line=line_no,
                                message=(
                                    f"Missing YAML macro '{missing_key}' required by "
                                    f"{yaml_target.name if yaml_target is not None else 'loaded YAML'} "
                                    f"for '{module_script_name}'"
                                ),
                                target=yaml_target,
                            )
                        )
                    extra_passed_keys = passed_keys - command_defined_keys
                    for unused_key in sorted(extra_passed_keys - yaml_used_keys):
                        issues.append(
                            ValidationIssue(
                                severity="warning",
                                source=path,
                                line=line_no,
                                message=(
                                    f"Macro '{unused_key}' is passed to '{module_script_name}' but not used "
                                    f"in {yaml_target.name if yaml_target is not None else 'the loaded YAML file'}"
                                ),
                                target=yaml_target,
                            )
                        )
                if module_script_name == "loadPLCFile.cmd" and plc_unresolved_macro_usage is not None:
                    reserved_plc_keys = {"SELF_ID", "SELF", "M_ID", "M"}
                    passed_plc_keys = {key for key, _value in plc_macro_pairs}
                    defined_plc_keys = passed_plc_keys | reserved_plc_keys | set(env_values.keys())
                    for missing_key in sorted(plc_unresolved_macro_usage.required - defined_plc_keys):
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                source=path,
                                line=line_no,
                                message=(
                                    f"Missing PLC macro '{missing_key}' required by "
                                    f"{plc_target.name if plc_target is not None else 'the loaded PLC file'} "
                                    "for 'loadPLCFile.cmd'"
                                ),
                                target=plc_target,
                            )
                        )
                    raw_used_keys = plc_raw_macro_usage.used if plc_raw_macro_usage is not None else set()
                    for unused_key in sorted(passed_plc_keys - raw_used_keys - command_defined_keys):
                        issues.append(
                            ValidationIssue(
                                severity="warning",
                                source=path,
                                line=line_no,
                                message=(
                                    f"PLC macro '{unused_key}' is passed to 'loadPLCFile.cmd' but not used "
                                    f"in {plc_target.name if plc_target is not None else 'the loaded PLC file'}"
                                ),
                                target=plc_target,
                            )
                        )

        dbload_call = _extract_dbloadrecords_call(line)
        if dbload_call is not None:
            db_file, db_macros = dbload_call
            if db_file in {"ecmcPlcAnalog.db", "ecmcPlcBinary.db"}:
                expanded_db_macros = {key: _expand_text_macros(value, env_values) for key, value in db_macros.items()}
                plc_id, scope, variable_name = _parse_plc_asyn_name(expanded_db_macros.get("ASYN_NAME", ""))
                if scope == "static" and variable_name:
                    if plc_id is None:
                        issues.append(
                            ValidationIssue(
                                severity="warning",
                                source=path,
                                line=line_no,
                                message="Cannot determine PLC_ID from ASYN_NAME for PLC variable export",
                            )
                        )
                    elif plc_id not in plc_symbols_by_id:
                        issues.append(
                            ValidationIssue(
                                severity="warning",
                                source=path,
                                line=line_no,
                                message="Cannot verify PLC variable because PLC {} has not been loaded yet in this file".format(plc_id),
                            )
                        )
                    elif variable_name not in plc_symbols_by_id[plc_id]["static"]:
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                source=path,
                                line=line_no,
                                message="PLC static variable '{}' was not found in PLC {}".format(variable_name, plc_id),
                                target=plc_file_by_id.get(plc_id),
                            )
                        )
                elif scope == "global" and variable_name:
                    if variable_name not in plc_global_symbols:
                        issues.append(
                            ValidationIssue(
                                severity="error",
                                source=path,
                                line=line_no,
                                message="PLC global variable '{}' was not found in loaded PLC files".format(variable_name),
                            )
                        )

        resolved_command = _resolve_reference(_expand_text_macros(command_target, env_values), base_dir)
        if resolved_command is not None and not module_script_name:
            exists = resolved_command.exists()
            references.append(FileReference(path, resolved_command, "script", line_no, exists))
            if not exists:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        source=path,
                        line=line_no,
                        message=f"Missing nested script: {command_target}",
                        target=resolved_command,
                    )
                )
            elif _is_project_script(resolved_command):
                nested_scripts.append(resolved_command)

    return issues, references, nested_scripts


def _format_tree_details(expanded_key_map: Dict[str, str], preferred: List[str]) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for key in preferred:
        value = expanded_key_map.get(key, "")
        if value:
            rows.append((key, value))
            seen.add(key)
    for key in sorted(k for k, value in expanded_key_map.items() if value and k not in seen):
        rows.append((key, expanded_key_map[key]))
    return rows


def _format_applied_macro_details(
    macro_scope: Dict[str, str],
    macro_usage: Optional[FileMacroUsage],
    preferred: Optional[List[str]] = None,
) -> List[Tuple[str, str]]:
    if macro_usage is None:
        return []

    rows: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    preferred = preferred or []

    def value_for(key: str) -> str:
        if key in macro_scope and macro_scope[key] != "":
            return macro_scope[key]
        if key in macro_usage.required:
            return "<unresolved>"
        return "<file default>"

    for key in preferred:
        if key not in macro_usage.used or key in seen:
            continue
        rows.append((key, value_for(key)))
        seen.add(key)

    for key in sorted(k for k in macro_usage.used if k not in seen):
        rows.append((key, value_for(key)))

    return rows


def _format_command_macro_details(
    module_script_name: str,
    expanded_key_map: Dict[str, str],
    inventory: RepositoryInventory,
    preferred: List[str],
) -> List[Tuple[str, str]]:
    fallback_rows = _format_tree_details(expanded_key_map, preferred)
    macro_usage = inventory.module_macro_usage.get(module_script_name)
    if macro_usage is None or not macro_usage.used:
        return fallback_rows

    rows: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for key in preferred:
        if key in macro_usage.used and key in expanded_key_map and expanded_key_map[key]:
            rows.append((key, expanded_key_map[key]))
            seen.add(key)
    for key in sorted(k for k, value in expanded_key_map.items() if value and k in macro_usage.used and k not in seen):
        rows.append((key, expanded_key_map[key]))
    return rows


def _quote_startup_value(value: str) -> str:
    text = str(value).strip()
    if not text:
        return ""
    if (text.startswith("'") and text.endswith("'")) or (text.startswith('"') and text.endswith('"')):
        return text
    if "," in text or " " in text:
        return "'" + text.replace("'", "\\'") + "'"
    return text


def _render_startup_command(script_name: str, items: List[Tuple[str, str]]) -> str:
    rendered = []
    for key, value in items:
        cleaned = str(value).strip()
        if not cleaned:
            continue
        rendered.append("{}={}".format(key, _quote_startup_value(cleaned)))
    payload = ", ".join(rendered)
    if not payload:
        return "${SCRIPTEXEC} ${ecmccfg_DIR}%s\n" % script_name
    return '${SCRIPTEXEC} ${ecmccfg_DIR}%s "%s"\n' % (script_name, payload)


def _parse_extra_macro_items(raw_text: str) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for token in _split_top_level(raw_text or ""):
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        key = key.strip()
        value = _normalize_value(value.strip())
        if key:
            items.append((key, value))
    return items


def _lookup_ecmc_command_definitions(
    command_text: str,
    inventory: RepositoryInventory,
) -> List[EcmcCommandDefinition]:
    command_name = _extract_ecmc_inner_command_name(command_text)
    if not command_name:
        return []
    return list(inventory.ecmc_command_definitions.get(command_name, []))


def _normalize_ecmc_command_text(command_text: str) -> str:
    cleaned = _strip_wrapper_pairs(_normalize_value(command_text)).strip()
    if not cleaned:
        return ""
    if not cleaned.startswith("Cfg."):
        return cleaned
    match = re.match(r"Cfg\.(?P<name>[A-Za-z_][A-Za-z0-9_?]*)\((?P<args>.*)\)$", cleaned)
    if not match:
        return cleaned
    arguments = [token.strip() for token in _split_top_level(match.group("args"))]
    return "Cfg.{}({})".format(match.group("name"), ",".join(arguments))


def _extract_startup_objects_from_file(
    path: Path,
    text: str,
    inventory: RepositoryInventory,
    buffer_lookup: Optional[Dict[Path, str]] = None,
) -> Tuple[List[StartupObject], List[Tuple[Path, int]]]:
    objects: List[StartupObject] = []
    nested_scripts: List[Tuple[Path, int]] = []
    base_dir = path.parent
    env_values: Dict[str, str] = {}
    if inventory.ecmccfg_root is not None:
        config_root = inventory.ecmccfg_root.resolve() / "scripts"
        if not config_root.exists():
            config_root = inventory.ecmccfg_root.resolve()
        root_str = str(config_root)
        if not root_str.endswith("/"):
            root_str = f"{root_str}/"
        env_values["ecmccfg_DIR"] = root_str
        env_values["ECMC_CONFIG_ROOT"] = root_str
    current_master_id = 0
    next_slave_id = 0
    last_slave_id = None
    last_axis_line = None
    last_plc_id = None

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(COMMENT_PREFIXES):
            continue

        line = _strip_inline_comment(raw_line)
        if not line.strip():
            continue

        command_name = _extract_command_name(line)
        ecmc_config_call = _extract_ecmc_config_invocation(line)
        if ecmc_config_call is not None:
            wrapper_name, raw_command_text = ecmc_config_call
            normalized_raw_command_text = _normalize_ecmc_command_text(raw_command_text)
            expanded_command_text = _normalize_ecmc_command_text(_expand_text_macros(normalized_raw_command_text, env_values))
            command_defs = _lookup_ecmc_command_definitions(expanded_command_text, inventory)
            inner_command_name = _extract_ecmc_inner_command_name(expanded_command_text) or _extract_ecmc_inner_command_name(
                normalized_raw_command_text
            )
            title_name = inner_command_name or expanded_command_text or normalized_raw_command_text
            detail_rows: List[Tuple[str, str]] = [
                ("WRAPPER", wrapper_name),
                ("COMMAND", normalized_raw_command_text),
            ]
            if expanded_command_text and expanded_command_text != normalized_raw_command_text:
                detail_rows.append(("EXPANDED_COMMAND", expanded_command_text))
            if inner_command_name:
                detail_rows.append(("NAME", inner_command_name))
            if command_defs:
                function_names = ", ".join(sorted({definition.function_name for definition in command_defs if definition.function_name}))
                syntaxes = " | ".join(definition.syntax for definition in command_defs[:4])
                briefs = " | ".join(
                    definition.brief for definition in command_defs if definition.brief
                )
                header_paths = " | ".join(
                    str(definition.header) for definition in command_defs if definition.header is not None
                )
                if function_names:
                    detail_rows.append(("FUNCTION", function_names))
                if syntaxes:
                    detail_rows.append(("SYNTAX", syntaxes))
                if briefs:
                    detail_rows.append(("DESCRIPTION", briefs))
                if header_paths:
                    detail_rows.append(("HEADER", header_paths))
            summary_text = expanded_command_text or raw_command_text
            objects.append(
                StartupObject(
                    kind="ecmc_command",
                    source=path,
                    line=line_no,
                    title=title_name,
                    summary="{}: {}".format(wrapper_name, summary_text),
                    details=detail_rows,
                )
            )
        if command_name == "require":
            module_name, version, require_macro_pairs = _parse_require_invocation(line)
            for key, value in require_macro_pairs:
                expanded_value = _expand_text_macros(value, env_values)
                env_values[key] = expanded_value
                if key == "MASTER_ID":
                    master_id = _parse_int_value(expanded_value)
                    if master_id is not None:
                        current_master_id = master_id
                        env_values["MASTER_ID"] = str(master_id)
                        env_values["ECMC_EC_MASTER_ID"] = str(master_id)
            linked_file_details: List[Tuple[str, str]] = []
            if inventory.ecmccfg_root is not None and module_name == "ecmccfg":
                startup_macro_map = {
                    key: _expand_text_macros(value, env_values)
                    for key, value in require_macro_pairs
                    if value
                }
                if version and "ECMC_VER" not in startup_macro_map:
                    startup_macro_map["ECMC_VER"] = version
                linked_file_details = _format_tree_details(
                    startup_macro_map,
                    ["ECMC_VER", "SYS", "ENG_MODE", "MASTER_ID", "MODE", "EC_RATE", "PVA", "INIT", "SCRIPTEXEC"],
                )

            require_details: List[Tuple[str, str]] = []
            if module_name:
                require_details.append(("MODULE", module_name))
            if version:
                require_details.append(("VERSION", version))
            summary_parts = []
            if module_name:
                summary_parts.append("MODULE={}".format(module_name))
            if version:
                summary_parts.append("VERSION={}".format(version))
            if not summary_parts:
                summary_parts.append("require")
            objects.append(
                StartupObject(
                    kind="require",
                    source=path,
                    line=line_no,
                    title="Require {}".format(module_name or "module"),
                    summary=", ".join(summary_parts),
                    details=require_details,
                    linked_file_details=linked_file_details,
                )
            )

        env_assignment = _extract_epics_env_assignment(line)
        if env_assignment is not None:
            env_name, env_value = env_assignment
            expanded_env_value = _expand_text_macros(env_value, env_values)
            env_values[env_name] = expanded_env_value
            objects.append(
                StartupObject(
                    kind="macro",
                    source=path,
                    line=line_no,
                    title="Macro {}".format(env_name),
                    summary="{}={}".format(env_name, expanded_env_value or env_value),
                    details=[("NAME", env_name), ("VALUE", env_value)],
                )
            )
            numeric_env_value = _parse_int_value(expanded_env_value)
            if env_name in {"MASTER_ID", "ECMC_EC_MASTER_ID"} and numeric_env_value is not None:
                current_master_id = numeric_env_value
                env_values["MASTER_ID"] = str(numeric_env_value)
                env_values["ECMC_EC_MASTER_ID"] = str(numeric_env_value)
            elif env_name == "SLAVE_ID" and numeric_env_value is not None:
                next_slave_id = numeric_env_value
            elif env_name in {"ECMC_PLC_ID", "PLC_ID"} and numeric_env_value is not None:
                last_plc_id = numeric_env_value

        unset_name = _extract_epics_env_unset(line)
        if unset_name:
            env_values.pop(unset_name, None)

        command_target = _extract_script_target(line)
        module_script_name = _extract_module_script_name(command_target)
        macro_payload = _extract_script_call_macro_text(line)
        payload_pairs, _malformed_macros = _parse_macro_payload(macro_payload)
        key_values = payload_pairs if macro_payload else _iter_key_values(line)
        expanded_key_map = {key: _expand_text_macros(value, env_values) for key, value in key_values if value}

        if module_script_name == "addMaster.cmd":
            master_id = _parse_int_value(expanded_key_map.get("MASTER_ID", env_values.get("MASTER_ID", "0")))
            if master_id is not None:
                current_master_id = master_id
                env_values["MASTER_ID"] = str(master_id)
                env_values["ECMC_EC_MASTER_ID"] = str(master_id)
            objects.append(
                StartupObject(
                    kind="master",
                    source=path,
                    line=line_no,
                    title="Master {}".format(env_values.get("MASTER_ID", str(current_master_id or 0))),
                    summary="MASTER_ID={}".format(env_values.get("MASTER_ID", str(current_master_id or 0))),
                    details=_format_tree_details(expanded_key_map, ["MASTER_ID"]),
                )
            )

        if module_script_name == "setRecordUpdateRate.cmd":
            rate_ms = expanded_key_map.get("RATE_MS", env_values.get("ECMC_EC_SAMPLE_RATE_MS", ""))
            if rate_ms:
                env_values["ECMC_SAMPLE_RATE_MS"] = rate_ms
            detail_rows = _format_tree_details(expanded_key_map, ["RATE_MS"])
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["RATE_MS"],
            )
            objects.append(
                StartupObject(
                    kind="record_update_rate",
                    source=path,
                    line=line_no,
                    title="Set Record Rate",
                    summary="RATE_MS={}".format(rate_ms or "<default>"),
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "restoreRecordUpdateRate.cmd":
            restored_rate = env_values.get("ECMC_SAMPLE_RATE_MS_ORIGINAL", env_values.get("ECMC_EC_SAMPLE_RATE_MS", ""))
            if restored_rate:
                env_values["ECMC_SAMPLE_RATE_MS"] = restored_rate
            objects.append(
                StartupObject(
                    kind="restore_record_update_rate",
                    source=path,
                    line=line_no,
                    title="Restore Record Rate",
                    summary="Restore startup record rate",
                    details=[],
                    command_details=[],
                )
            )

        if module_script_name == "applyConfig.cmd":
            env_values["ECMC_EC_APPLY_CFG_DONE"] = "1"
            objects.append(
                StartupObject(
                    kind="apply_config",
                    source=path,
                    line=line_no,
                    title="Apply Config",
                    summary="Apply EtherCAT bus configuration",
                    details=[],
                    command_details=[],
                )
            )

        hw_desc = expanded_key_map.get("HW_DESC", env_values.get("HW_DESC", ""))
        if module_script_name in {"addSlave.cmd", "configureSlave.cmd"}:
            requested_slave_id = expanded_key_map.get("SLAVE_ID", env_values.get("SLAVE_ID", str(next_slave_id)))
            assigned_slave_id = _parse_int_value(requested_slave_id)
            if assigned_slave_id is None:
                assigned_slave_id = next_slave_id
            next_slave_id = assigned_slave_id + 1
            last_slave_id = assigned_slave_id
            env_values["ECMC_EC_SLAVE_NUM"] = str(assigned_slave_id)
            env_values["SLAVE_ID"] = str(next_slave_id)
            if hw_desc:
                env_values["HW_DESC"] = hw_desc

            config_target = None
            config_value = expanded_key_map.get("CONFIG", "")
            if config_value:
                config_target = _resolve_reference(config_value, base_dir)
                if config_target is None and hw_desc and "${" not in hw_desc and "$(" not in hw_desc:
                    config_name = "ecmc{}{}.cmd".format(hw_desc, config_value)
                    config_matches = inventory.hardware_configs.get(config_name, [])
                    if config_matches:
                        config_target = config_matches[0]
            summary = "SLAVE_ID={}, HW_DESC={}".format(assigned_slave_id, hw_desc or "<unset>")
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["SLAVE_ID", "HW_DESC", "CONFIG", "LOCAL_CONFIG", "MACROS", "SUBST_FILE"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["SLAVE_ID", "HW_DESC", "CONFIG", "LOCAL_CONFIG", "MACROS", "SUBST_FILE"],
            )
            objects.append(
                StartupObject(
                    kind="slave",
                    source=path,
                    line=line_no,
                    title="Slave {} {}".format(assigned_slave_id, hw_desc).strip(),
                    summary=summary,
                    slave_id=assigned_slave_id,
                    linked_file=config_target,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "applySlaveConfig.cmd":
            parent_slave_id = _parse_int_value(
                expanded_key_map.get("SLAVE_ID", env_values.get("ECMC_EC_SLAVE_NUM", ""))
            )
            if parent_slave_id is None:
                parent_slave_id = last_slave_id
            if hw_desc:
                env_values["HW_DESC"] = hw_desc
            config_target = None
            local_config = expanded_key_map.get("LOCAL_CONFIG", "")
            config_value = expanded_key_map.get("CONFIG", "")
            if local_config:
                config_target = _resolve_reference(local_config, base_dir)
            elif config_value:
                config_target = _resolve_reference(config_value, base_dir)
                if config_target is None and hw_desc and "${" not in hw_desc and "$(" not in hw_desc:
                    config_name = "ecmc{}{}.cmd".format(hw_desc, config_value)
                    config_matches = inventory.hardware_configs.get(config_name, [])
                    if config_matches:
                        config_target = config_matches[0]
            summary_target = local_config or config_value or "<unset>"
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["CONFIG", "LOCAL_CONFIG", "SLAVE_ID", "HW_DESC"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["CONFIG", "LOCAL_CONFIG", "SLAVE_ID", "HW_DESC"],
            )
            objects.append(
                StartupObject(
                    kind="slave_config",
                    source=path,
                    line=line_no,
                    title="Slave Config {}".format(Path(summary_target).name if local_config else summary_target).strip(),
                    summary="CONFIG={}".format(summary_target),
                    parent_slave_id=parent_slave_id,
                    linked_file=config_target,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name and _is_yaml_loader_script(module_script_name):
            file_value = expanded_key_map.get("FILE", "")
            yaml_target = _resolve_reference(file_value, base_dir) if file_value else None
            yaml_macro_usage = None
            yaml_scope: Dict[str, str] = {}
            if yaml_target is not None:
                yaml_text = _read_text_from_buffers(yaml_target, buffer_lookup)
                if yaml_text is not None:
                    yaml_macro_usage = _scan_file_macro_usage(yaml_text)
                    yaml_scope = dict(env_values)
                    yaml_scope.update(expanded_key_map)
            schema_kind = _yaml_loader_schema_kind(module_script_name) or "yaml"
            title_name = Path(file_value).name if file_value else module_script_name
            if schema_kind == "axis":
                axis_id = expanded_key_map.get("AXIS_ID", "?")
                axis_name = expanded_key_map.get("AX_NAME", title_name)
                title_name = "Axis {}: {}".format(axis_id, axis_name).strip()
            elif schema_kind == "encoder":
                title_name = "Encoder {}".format(title_name)
            elif schema_kind == "plc":
                title_name = "PLC {}".format(title_name)
            summary = "FILE={}".format(file_value or "<unset>")
            if "AX_NAME" in expanded_key_map:
                summary = "AX_NAME={}, {}".format(expanded_key_map["AX_NAME"], summary)
            elif "AXIS_ID" in expanded_key_map:
                summary = "AXIS_ID={}, {}".format(expanded_key_map["AXIS_ID"], summary)
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["FILE", "AX_NAME", "AXIS_ID", "DRV_SID", "ENC_SID", "DRV_CH", "ENC_CH", "DEV", "PREFIX"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["FILE", "DEV", "PREFIX", "AXIS_ID", "DRV_SID", "ENC_SID", "DRV_CH", "ENC_CH", "AX_NAME"],
            )
            linked_file_rows = _format_applied_macro_details(
                yaml_scope,
                yaml_macro_usage,
                ["AX_NAME", "AXIS_ID", "DRV_SID", "ENC_SID", "DRV_CH", "ENC_CH", "DEV", "PREFIX"],
            )
            objects.append(
                StartupObject(
                    kind=schema_kind,
                    source=path,
                    line=line_no,
                    title=title_name,
                    summary=summary,
                    parent_axis_line=last_axis_line if schema_kind == "encoder" else None,
                    linked_file=yaml_target,
                    details=detail_rows,
                    command_details=command_rows,
                    linked_file_details=linked_file_rows,
                )
            )
            if schema_kind == "axis":
                last_axis_line = line_no

        if module_script_name == "configureAxis.cmd":
            config_value = expanded_key_map.get("CONFIG", "")
            config_target = _resolve_reference(config_value, base_dir) if config_value else None
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["CONFIG", "DEV", "CLEAR_VARS_CMD", "CFG_MACROS"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["CONFIG", "DEV", "CLEAR_VARS_CMD", "CFG_MACROS"],
            )
            axis_name = Path(config_value).name if config_value else "axis"
            summary = "CONFIG={}".format(config_value or "<unset>")
            if expanded_key_map.get("DEV"):
                summary = "DEV={}, {}".format(expanded_key_map["DEV"], summary)
            objects.append(
                StartupObject(
                    kind="configured_axis",
                    source=path,
                    line=line_no,
                    title="Configure Axis {}".format(axis_name),
                    summary=summary,
                    linked_file=config_target,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "loadPLCFile.cmd":
            file_value = expanded_key_map.get("FILE", "")
            plc_target = _resolve_reference(file_value, base_dir) if file_value else None
            plc_id = _normalize_value(expanded_key_map.get("PLC_ID", env_values.get("ECMC_PLC_ID", "0"))) or "0"
            parsed_plc_id = _parse_int_value(plc_id)
            if parsed_plc_id is not None:
                last_plc_id = parsed_plc_id
                env_values["ECMC_PLC_ID"] = str(parsed_plc_id)
            plc_scope: Dict[str, str] = {}
            plc_macro_usage = None
            plc_payload = expanded_key_map.get("PLC_MACROS", "")
            plc_macro_pairs: List[Tuple[str, str]] = []
            if plc_payload:
                plc_macro_pairs, _malformed_plc_macros = _parse_macro_payload(plc_payload)
            if plc_target is not None:
                plc_text = _read_text_from_buffers(plc_target, buffer_lookup)
                if plc_text is not None:
                    plc_scope = dict(env_values)
                    plc_scope.update({key: value for key, value in plc_macro_pairs})
                    plc_scope["SELF_ID"] = plc_id
                    plc_scope["SELF"] = "plc{}".format(plc_id)
                    plc_scope["M_ID"] = str(current_master_id)
                    plc_scope["M"] = "ec{}".format(current_master_id)
                    plc_macro_usage = _scan_file_macro_usage(plc_text)
            summary = "PLC_ID={}, FILE={}".format(plc_id, file_value or "<unset>")
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["FILE", "PLC_ID", "SAMPLE_RATE_MS", "PLC_MACROS", "INC", "DESC"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["FILE", "PLC_ID", "SAMPLE_RATE_MS", "PLC_MACROS", "INC", "DESC"],
            )
            linked_file_rows = _format_applied_macro_details(
                plc_scope,
                plc_macro_usage,
                ["SELF_ID", "SELF", "M_ID", "M"] + [key for key, _value in plc_macro_pairs],
            )
            objects.append(
                StartupObject(
                    kind="plc",
                    source=path,
                    line=line_no,
                    title="PLC {}".format(plc_id),
                    summary=summary,
                    parent_plc_id=parsed_plc_id,
                    linked_file=plc_target,
                    details=detail_rows,
                    command_details=command_rows,
                    linked_file_details=linked_file_rows,
                )
            )

        dbload_call = _extract_dbloadrecords_call(line)
        if dbload_call is not None:
            db_file, db_macros = dbload_call
            expanded_db_macros = {key: _expand_text_macros(value, env_values) for key, value in db_macros.items()}
            plc_var_kind = ""
            if db_file == "ecmcPlcAnalog.db":
                plc_var_kind = "plcvar_analog"
            elif db_file == "ecmcPlcBinary.db":
                plc_var_kind = "plcvar_binary"
            if plc_var_kind:
                asyn_name = expanded_db_macros.get("ASYN_NAME", "")
                rec_name = expanded_db_macros.get("REC_NAME", "") or expanded_db_macros.get("NAME", "")
                plc_id = last_plc_id
                plc_match = re.search(r"\bplc(?:s\.)?plc(\d+)\.", asyn_name)
                if plc_match:
                    plc_id = _parse_int_value(plc_match.group(1))
                summary = "ASYN_NAME={}".format(asyn_name or "<unset>")
                if rec_name:
                    summary = "REC_NAME={}, {}".format(rec_name, summary)
                objects.append(
                    StartupObject(
                        kind=plc_var_kind,
                        source=path,
                        line=line_no,
                        title=("PLC Analog " if plc_var_kind == "plcvar_analog" else "PLC Binary ")
                        + (rec_name or asyn_name or "variable"),
                        summary=summary,
                        parent_plc_id=plc_id,
                    details=_format_tree_details(
                            expanded_db_macros,
                            ["P", "PORT", "ASYN_NAME", "REC_NAME", "TSE", "T_SMP_MS"],
                        ),
                    )
                )

        if module_script_name == "addMasterSlaveSM.cmd":
            sm_id = _normalize_value(expanded_key_map.get("SM_ID", env_values.get("SM_ID", "0"))) or "0"
            parsed_sm_id = _parse_int_value(sm_id)
            if parsed_sm_id is not None:
                env_values["ECMC_SM_ID"] = str(parsed_sm_id)
                env_values["SM_ID"] = str(parsed_sm_id + 1)
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["NAME", "MST_GRP_NAME", "SLV_GRP_NAME", "MST_DISABLE", "SLV_DISABLE", "SM_ID"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["NAME", "MST_GRP_NAME", "SLV_GRP_NAME", "MST_DISABLE", "SLV_DISABLE", "SM_ID"],
            )
            objects.append(
                StartupObject(
                    kind="master_slave_sm",
                    source=path,
                    line=line_no,
                    title="Master/Slave SM {}".format(expanded_key_map.get("NAME", sm_id or "unnamed")),
                    summary="NAME={}, MST_GRP_NAME={}, SLV_GRP_NAME={}".format(
                        expanded_key_map.get("NAME", "<unset>"),
                        expanded_key_map.get("MST_GRP_NAME", "<unset>"),
                        expanded_key_map.get("SLV_GRP_NAME", "<unset>"),
                    ),
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "loadSubstConfig.cmd":
            file_value = expanded_key_map.get("FILE", "")
            subst_target = _resolve_reference(file_value, base_dir) if file_value else None
            detail_rows = _format_tree_details(expanded_key_map, ["FILE", "MACROS"])
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["FILE", "MACROS"],
            )
            objects.append(
                StartupObject(
                    kind="subst_config",
                    source=path,
                    line=line_no,
                    title="Subst Config {}".format(Path(file_value).name if file_value else "file"),
                    summary="FILE={}".format(file_value or "<unset>"),
                    linked_file=subst_target,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "pvtControllerConfig.cmd":
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["TRG_EC_ENTRY", "TRG_DUR_S", "NAXES", "NPOINTS", "NREADBACK", "NPULSES", "MAX_SIZE", "SOFT_TRG_FLNK"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["TRG_EC_ENTRY", "TRG_DUR_S", "NAXES", "NPOINTS", "NREADBACK", "NPULSES", "MAX_SIZE", "SOFT_TRG_FLNK"],
            )
            summary_parts: List[str] = []
            if expanded_key_map.get("TRG_EC_ENTRY"):
                summary_parts.append("TRG_EC_ENTRY={}".format(expanded_key_map["TRG_EC_ENTRY"]))
            if expanded_key_map.get("NAXES"):
                summary_parts.append("NAXES={}".format(expanded_key_map["NAXES"]))
            objects.append(
                StartupObject(
                    kind="pvt_controller",
                    source=path,
                    line=line_no,
                    title="PVT Controller",
                    summary=", ".join(summary_parts) if summary_parts else "Profile move controller",
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "loadPlugin.cmd":
            file_value = expanded_key_map.get("FILE", "")
            plugin_target = _resolve_reference(file_value, base_dir) if file_value else None
            plugin_id = _normalize_value(expanded_key_map.get("PLUGIN_ID", env_values.get("PLUGIN_ID", "0"))) or "0"
            summary = "PLUGIN_ID={}, FILE={}".format(plugin_id, file_value or "<unset>")
            detail_rows = _format_tree_details(expanded_key_map, ["FILE", "PLUGIN_ID", "CONFIG", "REPORT"])
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["FILE", "PLUGIN_ID", "CONFIG", "REPORT"],
            )
            objects.append(
                StartupObject(
                    kind="plugin",
                    source=path,
                    line=line_no,
                    title="Plugin {}".format(plugin_id),
                    summary=summary,
                    linked_file=plugin_target,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "loadLUTFile.cmd":
            file_value = expanded_key_map.get("FILE", "")
            lut_target = _resolve_reference(file_value, base_dir) if file_value else None
            lut_id = _normalize_value(expanded_key_map.get("LUT_ID", env_values.get("LUT_ID", "0"))) or "0"
            parsed_lut_id = _parse_int_value(lut_id)
            if parsed_lut_id is not None:
                env_values["ECMC_LUT_ID"] = str(parsed_lut_id)
                env_values["LUT_ID"] = str(parsed_lut_id + 1)
            detail_rows = _format_tree_details(expanded_key_map, ["FILE", "LUT_ID"])
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["FILE", "LUT_ID"],
            )
            objects.append(
                StartupObject(
                    kind="lut",
                    source=path,
                    line=line_no,
                    title="LUT {}".format(lut_id),
                    summary="LUT_ID={}, FILE={}".format(lut_id, file_value or "<unset>"),
                    linked_file=lut_target,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "addDataStorage.cmd":
            ds_id = _normalize_value(expanded_key_map.get("DS_ID", env_values.get("DS_ID", "0"))) or "0"
            ds_size = expanded_key_map.get("DS_SIZE", "")
            summary = "DS_ID={}, DS_SIZE={}".format(ds_id, ds_size or "<unset>")
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["DS_SIZE", "DS_ID", "DS_TYPE", "SAMPLE_RATE_MS", "DS_DEBUG", "DESC"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["DS_SIZE", "DS_ID", "DS_TYPE", "SAMPLE_RATE_MS", "DS_DEBUG", "DESC"],
            )
            objects.append(
                StartupObject(
                    kind="datastorage",
                    source=path,
                    line=line_no,
                    title="DataStorage {}".format(ds_id),
                    summary=summary,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "addEcSdoRT.cmd":
            slave_id = _parse_int_value(expanded_key_map.get("SLAVE_ID", env_values.get("ECMC_EC_SLAVE_NUM", "")))
            title_name = expanded_key_map.get("NAME", "") or "unnamed"
            summary = "SLAVE_ID={}, INDEX={}, SUBINDEX={}".format(
                slave_id if slave_id is not None else "?",
                expanded_key_map.get("INDEX", ""),
                expanded_key_map.get("SUBINDEX", ""),
            )
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["SLAVE_ID", "INDEX", "SUBINDEX", "DT", "NAME", "P_SCRIPT"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["SLAVE_ID", "INDEX", "SUBINDEX", "DT", "NAME", "P_SCRIPT"],
            )
            objects.append(
                StartupObject(
                    kind="ecsdo",
                    source=path,
                    line=line_no,
                    title="EcSdo {}".format(title_name),
                    summary=summary,
                    parent_slave_id=slave_id,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "addEcDataItem.cmd":
            slave_id = _parse_int_value(
                expanded_key_map.get("STRT_ENTRY_S_ID", env_values.get("ECMC_EC_SLAVE_NUM", ""))
            )
            title_name = expanded_key_map.get("NAME", "") or "unnamed"
            summary = "SLAVE_ID={}, ENTRY={}".format(
                slave_id if slave_id is not None else "?",
                expanded_key_map.get("STRT_ENTRY_NAME", ""),
            )
            detail_rows = _format_tree_details(
                expanded_key_map,
                [
                    "STRT_ENTRY_S_ID",
                    "STRT_ENTRY_NAME",
                    "OFFSET_BYTE",
                    "OFFSET_BITS",
                    "RW",
                    "DT",
                    "NAME",
                    "P_SCRIPT",
                    "REC_FIELDS",
                    "REC_TYPE",
                    "INIT_VAL",
                    "LOAD_RECS",
                ],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                [
                    "STRT_ENTRY_S_ID",
                    "STRT_ENTRY_NAME",
                    "OFFSET_BYTE",
                    "OFFSET_BITS",
                    "RW",
                    "DT",
                    "NAME",
                    "P_SCRIPT",
                    "REC_FIELDS",
                    "REC_TYPE",
                    "INIT_VAL",
                    "LOAD_RECS",
                ],
            )
            objects.append(
                StartupObject(
                    kind="ecdataitem",
                    source=path,
                    line=line_no,
                    title="EcDataItem {}".format(title_name),
                    summary=summary,
                    parent_slave_id=slave_id,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        if module_script_name == "applyComponent.cmd":
            component_name = expanded_key_map.get("COMP", "") or expanded_key_map.get("EC_COMP_TYPE", "")
            parent_slave_id = _parse_int_value(
                expanded_key_map.get("COMP_S_ID", env_values.get("ECMC_EC_SLAVE_NUM", ""))
            )
            if parent_slave_id is None:
                parent_slave_id = last_slave_id
            channel_id = expanded_key_map.get("CH_ID", "1") or "1"
            summary_parts = []
            if component_name:
                summary_parts.append("COMP={}".format(component_name))
            if parent_slave_id is not None:
                summary_parts.append("SLAVE_ID={}".format(parent_slave_id))
            summary_parts.append("CH_ID={}".format(channel_id))
            detail_rows = _format_tree_details(
                expanded_key_map,
                ["COMP", "EC_COMP_TYPE", "COMP_S_ID", "CH_ID", "MACROS"],
            )
            command_rows = _format_command_macro_details(
                module_script_name,
                expanded_key_map,
                inventory,
                ["COMP", "EC_COMP_TYPE", "COMP_S_ID", "CH_ID", "MACROS"],
            )
            objects.append(
                StartupObject(
                    kind="component",
                    source=path,
                    line=line_no,
                    title="Component {}".format(component_name or "unnamed"),
                    summary=", ".join(summary_parts),
                    parent_slave_id=parent_slave_id,
                    details=detail_rows,
                    command_details=command_rows,
                )
            )

        resolved_command = _resolve_reference(_expand_text_macros(command_target, env_values), base_dir)
        if (
            resolved_command is not None
            and _is_project_script(resolved_command)
            and not module_script_name
            and not _is_internal_helper_script(resolved_command, inventory)
        ):
            nested_scripts.append((resolved_command, line_no))

    return objects, nested_scripts


def build_startup_tree(
    startup_path: Path,
    startup_text: str,
    inventory: RepositoryInventory,
    buffer_lookup: Optional[Dict[Path, str]] = None,
) -> StartupTreeModel:
    files: List[StartupFileNode] = []
    queued: List[Tuple[Optional[Path], Path, int]] = [(None, startup_path.resolve(), 1)]
    seen: Set[Path] = set()
    buffer_lookup = buffer_lookup or {}

    while queued:
        parent_path, current, parent_line = queued.pop(0)
        if current in seen:
            continue
        seen.add(current)

        if current == startup_path.resolve():
            text = startup_text
        elif current in buffer_lookup:
            text = buffer_lookup[current]
        elif current.exists():
            text = _read_text(current)
        else:
            text = ""

        objects, nested_scripts = _extract_startup_objects_from_file(current, text, inventory, buffer_lookup)
        files.append(StartupFileNode(path=current, parent_path=parent_path, parent_line=parent_line, objects=objects))
        for nested_path, line_no in nested_scripts:
            resolved_nested = nested_path.resolve()
            if resolved_nested not in seen:
                queued.append((current, resolved_nested, line_no))

    return StartupTreeModel(files=files)


def _project_macro_map_from_tree(startup_tree: StartupTreeModel) -> Dict[str, str]:
    macro_map: Dict[str, str] = {}
    for file_node in startup_tree.files:
        for obj in file_node.objects:
            if obj.kind == "macro":
                detail_map = dict(obj.details)
                name = detail_map.get("NAME", "").strip()
                value = detail_map.get("VALUE", "").strip()
                if name and value:
                    macro_map[name] = value
            elif obj.kind == "require":
                for key, value in obj.linked_file_details:
                    if key and value:
                        macro_map[key] = value
    return macro_map


def _validate_axis_identity_uniqueness(
    startup_tree: StartupTreeModel,
    inventory: RepositoryInventory,
    buffer_lookup: Optional[Dict[Path, str]] = None,
) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    axis_id_seen: Dict[str, Tuple[StartupObject, Path]] = {}
    epics_name_seen: Dict[str, Tuple[StartupObject, Path]] = {}
    global_macros = _project_macro_map_from_tree(startup_tree)

    for file_node in startup_tree.files:
        for obj in file_node.objects:
            if obj.kind != "axis" or obj.linked_file is None:
                continue
            yaml_text = _read_text_from_buffers(obj.linked_file, buffer_lookup)
            if yaml_text is None:
                continue

            macro_scope = dict(global_macros)
            for key, value in obj.command_details:
                macro_scope[key] = value
            for key, value in obj.linked_file_details:
                macro_scope[key] = value

            expanded_yaml = _expand_text_macros(yaml_text, macro_scope)
            parsed_entries = _parse_simple_yaml_paths(expanded_yaml)
            value_by_path = {entry.path: entry.value for entry in parsed_entries if entry.value is not None}
            axis_id = _normalize_value(value_by_path.get("axis.id", "") or "")
            epics_name = _normalize_value(value_by_path.get("epics.name", "") or "")

            if axis_id:
                previous = axis_id_seen.get(axis_id)
                if previous is not None:
                    previous_obj, previous_target = previous
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=obj.source,
                            line=obj.line,
                            message=(
                                "Duplicate axis.id '{}' for '{}' and '{}'"
                            ).format(axis_id, previous_obj.title, obj.title),
                            target=obj.linked_file,
                        )
                    )
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=previous_obj.source,
                            line=previous_obj.line,
                            message=(
                                "Duplicate axis.id '{}' for '{}' and '{}'"
                            ).format(axis_id, previous_obj.title, obj.title),
                            target=previous_target,
                        )
                    )
                else:
                    axis_id_seen[axis_id] = (obj, obj.linked_file)

            if epics_name:
                previous = epics_name_seen.get(epics_name)
                if previous is not None:
                    previous_obj, previous_target = previous
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=obj.source,
                            line=obj.line,
                            message=(
                                "Duplicate epics.name '{}' for '{}' and '{}'"
                            ).format(epics_name, previous_obj.title, obj.title),
                            target=obj.linked_file,
                        )
                    )
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=previous_obj.source,
                            line=previous_obj.line,
                            message=(
                                "Duplicate epics.name '{}' for '{}' and '{}'"
                            ).format(epics_name, previous_obj.title, obj.title),
                            target=previous_target,
                        )
                    )
                else:
                    epics_name_seen[epics_name] = (obj, obj.linked_file)

    return issues


def _validate_extended_startup_object_relationships(
    startup_tree: StartupTreeModel,
    inventory: RepositoryInventory,
    buffer_lookup: Optional[Dict[Path, str]] = None,
) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    global_macros = _project_macro_map_from_tree(startup_tree)
    axis_groups_by_source: Dict[Path, Set[str]] = {}
    pvt_axis_count_by_source: Dict[Path, int] = {}

    for file_node in startup_tree.files:
        source_path = file_node.path.resolve()
        axis_groups_by_source.setdefault(source_path, set())
        pvt_axis_count_by_source.setdefault(source_path, 0)
        for obj in file_node.objects:
            if obj.kind != "axis" or obj.linked_file is None:
                continue
            yaml_text = _read_text_from_buffers(obj.linked_file, buffer_lookup)
            if yaml_text is None:
                continue
            macro_scope = dict(global_macros)
            for key, value in obj.command_details:
                macro_scope[key] = value
            for key, value in obj.linked_file_details:
                macro_scope[key] = value
            expanded_yaml = _expand_text_macros(yaml_text, macro_scope)
            parsed_entries = _parse_simple_yaml_paths(expanded_yaml)
            value_by_path = {entry.path: entry.value for entry in parsed_entries if entry.value is not None}
            axis_group = _normalize_value(value_by_path.get("axis.group", "") or "")
            if axis_group:
                axis_groups_by_source[source_path].add(axis_group)
            if any(
                entry.path in {"axis.pvt", "epics.motorRecord.pvt"}
                or entry.path.startswith("axis.pvt.")
                or entry.path.startswith("epics.motorRecord.pvt.")
                for entry in parsed_entries
            ):
                pvt_axis_count_by_source[source_path] += 1

    for file_node in startup_tree.files:
        source_path = file_node.path.resolve()
        known_groups = axis_groups_by_source.get(source_path, set())
        pvt_axis_count = pvt_axis_count_by_source.get(source_path, 0)
        for obj in file_node.objects:
            detail_map = dict(obj.details)
            if obj.kind == "master_slave_sm":
                master_group = detail_map.get("MST_GRP_NAME", "").strip()
                slave_group = detail_map.get("SLV_GRP_NAME", "").strip()
                if not known_groups:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            source=obj.source,
                            line=obj.line,
                            message=(
                                "Cannot verify master/slave groups for '{}' because no axis.group values were found "
                                "in axis YAML files loaded from this startup file"
                            ).format(obj.title),
                        )
                    )
                    continue
                if master_group and master_group not in known_groups:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=obj.source,
                            line=obj.line,
                            message="MST_GRP_NAME '{}' was not found in any loaded axis.group value".format(master_group),
                        )
                    )
                if slave_group and slave_group not in known_groups:
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            source=obj.source,
                            line=obj.line,
                            message="SLV_GRP_NAME '{}' was not found in any loaded axis.group value".format(slave_group),
                        )
                    )
            elif obj.kind == "pvt_controller" and pvt_axis_count <= 0:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        source=obj.source,
                        line=obj.line,
                        message=(
                            "PVT controller is configured but no loaded axis YAML in this startup file declares PVT support"
                        ),
                    )
                )

    return issues


def validate_project(
    startup_path: Path,
    startup_text: str,
    inventory: RepositoryInventory,
    buffer_lookup: Optional[Dict[Path, str]] = None,
) -> ValidationResult:
    issues: List[ValidationIssue] = []
    references: List[FileReference] = []
    visited: List[Path] = []
    queued: List[Path] = [startup_path.resolve()]
    seen: Set[Path] = set()
    buffer_lookup = buffer_lookup or {}

    while queued:
        current = queued.pop(0)
        if current in seen:
            continue
        seen.add(current)
        visited.append(current)

        if current == startup_path.resolve():
            text = startup_text
        elif current in buffer_lookup:
            text = buffer_lookup[current]
        elif current.exists():
            text = _read_text(current)
        else:
            issues.append(
                ValidationIssue(
                    severity="error",
                    source=current,
                    line=1,
                    message=f"Referenced file does not exist: {current}",
                    target=current,
                )
            )
            continue

        file_issues, file_refs, nested_scripts = _validate_single_file(current, text, inventory, buffer_lookup)
        issues.extend(file_issues)
        references.extend(file_refs)
        for nested in nested_scripts:
            resolved_nested = nested.resolve()
            if resolved_nested not in seen:
                queued.append(resolved_nested)

    startup_tree = build_startup_tree(
        startup_path=startup_path,
        startup_text=startup_text,
        inventory=inventory,
        buffer_lookup=buffer_lookup,
    )
    issues.extend(_validate_axis_identity_uniqueness(startup_tree, inventory, buffer_lookup))
    issues.extend(_validate_extended_startup_object_relationships(startup_tree, inventory, buffer_lookup))

    return ValidationResult(issues=issues, references=references, visited_files=visited)



def starter_file_content(kind: str) -> str:
    if kind in {"axis", "encoder"}:
        return (_repository_root() / "templates" / (kind + ".yaml")).read_text(encoding="utf-8")
    if kind == "plc":
        return "# Starter PLC file\nVAR\nEND_VAR\n"
    return ""

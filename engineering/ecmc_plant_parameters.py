"""Structured editing of existing project JSON values, not Python plant code."""
import json
import math
import re


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    if isinstance(value, dict):
        for child in value.values():
            _finite(child)
    if isinstance(value, list):
        for child in value:
            _finite(child)


def _load(text):
    value = json.loads(text, object_pairs_hook=_unique)
    _finite(value)
    return value


def scalar_parameters(text):
    result = []
    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, path + (key,))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + (index,))
        elif path:
            result.append((path, value))
    visit(_load(text), ())
    return result


def replace_parameter(text, path, raw, metadata=False):
    data = _load(text)
    if not path:
        raise ValueError("Select a scalar parameter")
    try:
        parent = data
        for key in path[:-1]:
            parent = parent[key]
        old = parent[path[-1]]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Parameter no longer exists") from exc
    value = _load(raw)
    if isinstance(old, (dict, list)) or type(old) is not type(value):
        raise ValueError("Preserve the JSON value type; use raw source for structural changes")
    if metadata and path == ("ioc_name",) and (
            not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", value)):
        raise ValueError("Invalid simulation IOC name")
    parent[path[-1]] = value
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

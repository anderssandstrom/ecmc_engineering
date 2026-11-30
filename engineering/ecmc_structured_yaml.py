"""Edit explicit single-line YAML scalars without serializing the document."""
import re
from dataclasses import dataclass
from collections import Counter


@dataclass(frozen=True)
class Scalar:
    path: str
    line: int
    start: int
    end: int
    value: str


def comment_start(text):
    quote = None
    escaped = False
    for i, ch in enumerate(text):
        if escaped:
            escaped = False
        elif quote == '"' and ch == '\\':
            escaped = True
        elif quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == '#' and (i == 0 or text[i-1].isspace()):
            return i
    return len(text)


def scalar_rows(text):
    """Support simple mappings only; skip sequences, flow maps and block scalars."""
    stack = []
    rows = []
    blocked_indent = None
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        indent = len(line) - len(line.lstrip(' '))
        if blocked_indent is not None:
            if indent > blocked_indent:
                continue
            blocked_indent = None
        while stack and indent <= stack[-1][0]:
            stack.pop()
        m = re.match(r'^([ ]*)([A-Za-z_][A-Za-z0-9_.-]*):(?:[ ]+|$)', line)
        if not m:
            blocked_indent = indent
            continue
        path = '.'.join([key for _, key in stack] + [m.group(2)])
        rest = line[m.end():]
        value = rest[:comment_start(rest)].rstrip()
        if not value:
            stack.append((indent, m.group(2)))
        elif value.startswith(('|', '>', '[', '{', '&', '*', '!')):
            blocked_indent = indent
        else:
            rows.append(Scalar(path, number, m.end(), m.end()+len(value), value))
    counts = Counter(r.path for r in rows)
    return [r for r in rows if counts[r.path] == 1]


def replace_scalar(text, row, value):
    value = str(value).strip()
    if not value or '\n' in value or '\r' in value or value.startswith(('|','>','[','{','&','*','!')) or comment_start(value) != len(value):
        raise ValueError("Enter a single scalar; use Raw YAML for complex values.")
    if row not in scalar_rows(text):
        raise ValueError("Source changed; refresh the parameter view.")
    lines = text.splitlines(keepends=True)
    old = lines[row.line-1]
    lines[row.line-1] = old[:row.start]+value+old[row.end:]
    return ''.join(lines)

"""Conservative offline model coverage; never imports project code or opens CA."""
import re

DIGITAL = {'EL1004', 'EL1008', 'EL1808', 'EL1809', 'EL2004', 'EL2008', 'EL2808'}


def coverage(hardware):
    if not hardware or '$' in hardware or hardware.startswith('<'):
        return 'Unknown', 'Resolve the hardware macro before evaluating model coverage.'
    if hardware == 'EL7062_OPT' or hardware.startswith('EL7062_OPT_'):
        return 'Deferred', 'EL7062_OPT remains deferred; use a separately validated project plant.'
    if hardware in DIGITAL:
        return 'Manual', 'Native digital I/O only; no automatic loopback or physical coupling.'
    if re.fullmatch(r'EL(?:5021|5042|5101|5102)(?:[-_].*)?', hardware):
        return 'Manual', 'Native scalar encoder fields only; no automatic mechanical coupling.'
    if hardware in {'EL7041', 'EL7041-0052', 'EL7031', 'EL7047'} or hardware.startswith('EL7031-'):
        return 'Functional', 'Stepper model; verify scaling, counter width and mechanical limits.'
    if re.fullmatch(r'(?:E[A-Z]+72\d{2}|[A-Z]+7062)(?:[-_].*)?', hardware):
        if re.search(r'(?:^|[-_])(?:CST(?:CA)?|DMC)(?:[-_]|$)', hardware):
            return 'Unsupported', 'Generic CSV/CSP model does not implement this drive mode.'
        return 'Functional', 'CSV/CSP model; native records and configured channels must match.'
    if hardware in {'EK1100', 'EK1101', 'EK1122'}:
        return 'Passive', 'Bus topology only; no physical EtherCAT timing is simulated.'
    return 'Unknown', 'No verified generic model in this coverage list; review the project plant.'


def preflight_rows(objects):
    rows = []
    for obj in objects:
        if obj.kind != 'slave':
            continue
        hardware = dict(obj.details).get('HW_DESC', '')
        status, explanation = coverage(hardware)
        rows.append((str(obj.slave_id) if obj.slave_id is not None else '?',
                     hardware or '<unresolved>', status, explanation))
    return rows

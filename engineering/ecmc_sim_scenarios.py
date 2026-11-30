"""Data-only regression recipes. Loading never executes a command."""
import json
from .ecmc_plant_parameters import _load

SUITES = ('offline', 'inventory', 'motion', 'slit')


def validate_scenario(data):
    keys = {'version', 'image', 'suites', 'motion_cases', 'slit_cases', 'slit_loop'}
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError('Scenario must contain exactly: ' + ', '.join(sorted(keys)))
    if type(data['version']) is not int or data['version'] != 1:
        raise ValueError('Unsupported scenario version')
    if not isinstance(data['image'], str) or not data['image'].strip():
        raise ValueError('Specify a prebuilt image')
    for key in ('suites', 'motion_cases', 'slit_cases'):
        value = data[key]
        if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value):
            raise ValueError(key + ' must be a list of nonempty names')
        if len(value) != len(set(value)):
            raise ValueError('Duplicate names in ' + key)
    if not data['suites'] or any(x not in SUITES for x in data['suites']):
        raise ValueError('Select supported test suites')
    if data['slit_loop'] not in ('open', 'closed', 'both'):
        raise ValueError('Invalid slit loop')
    return data


def load_scenario(text):
    return validate_scenario(_load(text))


def dump_scenario(data):
    return json.dumps(validate_scenario(data), indent=2) + '\n'

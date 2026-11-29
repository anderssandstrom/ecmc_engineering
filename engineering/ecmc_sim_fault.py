"""One-shot scalar simulation injection; never starts a second plant model."""
import argparse
import os
from pathlib import Path
import re
import sys

FIELD = re.compile(r"(?:binaryInput[0-9]{2}|binaryInputs0[12]|encoderStatus0[12]|positionActual0[12](?:_2)?|driveStatus0[12])")


def field_name(prefix, master, slave, field):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", prefix):
        raise ValueError("Invalid simulation IOC prefix")
    if not (0 <= master <= 255 and 0 <= slave <= 65535) or not FIELD.fullmatch(field):
        raise ValueError("Unsupported simulation field or address")
    return f"{prefix}:SIM:ec{master}:s{slave}:{field}"


def validate_environment(environment):
    if (environment.get("ECMC_ONLINE_SESSION") != "simulation"
            or environment.get("EPICS_CA_AUTO_ADDR_LIST") != "NO"
            or environment.get("EPICS_CA_ADDR_LIST") != "127.0.0.1"):
        raise ValueError("Isolated simulation CA environment required")
    # Refuse inherited CA name servers, which could bypass the local address list.
    if environment.get("EPICS_CA_NAME_SERVERS"):
        raise ValueError("CA name servers must be disabled")


def inject_once(name, value, fields):
    """Use native feedback records only; release all CA handles on every outcome."""
    try:
        fields.connect()
        if name not in fields.writable or fields.writers[name].pvname != name:
            raise ValueError("Not a writable simulation feedback record")
        print("Before:", fields.read()[name], flush=True)
        fields.write(name, value)
        print("Immediate readback:", fields.read()[name], flush=True)
        print("One-shot write; running plant may overwrite it.", flush=True)
    finally:
        fields.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("master", type=int)
    parser.add_argument("slave", type=int)
    parser.add_argument("field")
    parser.add_argument("value", type=lambda v: int(v, 0))
    args = parser.parse_args()
    try:
        validate_environment(os.environ)
        name = field_name(args.prefix, args.master, args.slave, args.field)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecmccfg/tools/simulation"))
        from manual import Fields
        from epics import PV
        fields = Fields([name], 1, PV)
        inject_once(name, args.value, fields)
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()

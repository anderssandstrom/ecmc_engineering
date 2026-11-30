"""Opt-in local crash diagnostics; never upload or capture project contents."""
import faulthandler
import os
from pathlib import Path
import sys
import traceback
from datetime import datetime, timezone
import platform


def install():
    directory = Path(os.environ.get("ECMC_CRASH_DIR", str(Path.home()/".ecmc-engineering"/"crashes")))
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        path = directory / f"studio-{stamp}-{os.getpid()}.log"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        stream = os.fdopen(fd, "w", buffering=1)
    except OSError as exc:
        print("Crash diagnostics unavailable:", exc, file=sys.stderr)
        return None
    previous = sys.excepthook
    stream.write(f"Engineering Studio; Python {platform.python_version()}; {platform.system()} {platform.machine()}\n")
    def hook(kind, value, trace):
        try:
            traceback.print_exception(kind, value, trace, file=stream)
            stream.flush()
            print("Local crash log:", path, file=sys.stderr)
        finally:
            previous(kind, value, trace)
    sys.excepthook = hook
    faulthandler.enable(stream, all_threads=True)
    return stream, path

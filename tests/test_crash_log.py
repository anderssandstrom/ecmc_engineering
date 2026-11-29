import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from engineering import ecmc_crash

class CrashLogTests(unittest.TestCase):
    def test_local_log_and_chained_hook(self):
        old = sys.excepthook
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ECMC_CRASH_DIR": directory}), patch.object(ecmc_crash.faulthandler, "enable"), patch.object(sys, "excepthook") as previous:
            stream, path = ecmc_crash.install()
            try:
                sys.excepthook(ValueError, ValueError("sample failure"), None)
                previous.assert_called_once()
                self.assertIn("sample failure", path.read_text())
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            finally:
                stream.close()
        self.assertIs(sys.excepthook, old)

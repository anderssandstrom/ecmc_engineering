import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from engineering.ecmc_mechanics_qt import MechanicalPanel
from engineering.ecmc_engineering_qt import QtWidgets, QtCore

class MechanicalLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_modified_config_requires_new_check(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory)/"mechanics.json"
            config.write_text("{}")
            panel = MechanicalPanel(["python", "ioc.py", "--mechanics", str(config)], lambda: True)
            try:
                panel.checked = True
                panel.checked_digest = panel.configuration_digest()
                config.write_text('{"changed":true}')
                with patch.object(panel.process, "start") as start:
                    panel.launch(False)
                    start.assert_not_called()
                self.assertFalse(panel.checked)
                self.assertIn("changed", panel.status.text())
            finally:
                panel.close()

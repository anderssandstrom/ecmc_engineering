import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import time
import unittest
from pathlib import Path
from engineering.ecmc_engineering_qt import QtWidgets
from engineering.ecmc_project_acceptance_qt import AcceptancePanel


class AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_checker_requires_confirmation_and_running_simulation(self):
        with tempfile.TemporaryDirectory() as root:
            checker = Path(root) / "simulation" / "check.py"
            checker.parent.mkdir()
            checker.write_text("import os; print(os.environ['ECMC_SIM_IOC'])")
            active = [False]
            panel = AcceptancePanel(checker, "TESTSIM", lambda: active[0])
            try:
                self.assertFalse(panel.start_button.isEnabled())
                panel.confirm.setChecked(True)
                self.assertFalse(panel.start_button.isEnabled())
                active[0] = True
                panel.refresh_controls()
                self.assertTrue(panel.start_button.isEnabled())
                panel.start()
                deadline = time.monotonic() + 5
                while panel.is_running() and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.01)
                self.app.processEvents()
                self.assertEqual(panel.status.text(), "Passed")
                self.assertIn("TESTSIM", panel.output.toPlainText())
            finally:
                if panel.is_running():
                    panel.cancel()
                    panel.process.waitForFinished(2000)
                panel.close()

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import unittest
from unittest.mock import patch
from engineering.ecmc_simulation_qt import SimulationOptionsDialog, simulation_command
from engineering.ecmc_mechanics_qt import MechanicalPanel
from engineering.ecmc_engineering_qt import QtWidgets


class MechanicsStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_opt_in(self):
        d = SimulationOptionsDialog()
        self.assertTrue(d.uses_generic_plant())
        d.plant_source.setCurrentIndex(d.plant_source.findData("mechanical"))
        self.assertTrue(d.uses_mechanical_plant())
        self.assertFalse(d.uses_generic_plant())
        self.assertTrue(d.local_sources.isEnabled())
        self.assertFalse(d.local_sources.isChecked())
        d.local_sources.setChecked(True)
        d.plant_source.setCurrentIndex(d.plant_source.findData('generic'))
        d.plant_source.setCurrentIndex(d.plant_source.findData('mechanical'))
        self.assertTrue(d.local_sources.isChecked())
        d.close()

    def test_explicit_check_then_start(self):
        panel = MechanicalPanel(["python", "ioc.py"], lambda: True)
        self.assertFalse(panel.start_button.isEnabled())
        with patch.object(panel.process, "start") as start:
            panel.launch(False)
            start.assert_not_called()
            panel.launch(True)
            self.assertIn("--mechanics-check", start.call_args.args[1])
        panel.close()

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

    def test_auto_check_then_start(self):
        from qt_compat import QtCore
        panel = MechanicalPanel(["python", "ioc.py"], lambda: True)
        with patch.object(panel.process, "start") as start:
            panel.start_automatically()
            self.assertIn("--mechanics-check", start.call_args.args[1])
            panel.finished(0, QtCore.QProcess.NormalExit)
            self.app.processEvents()
            self.assertEqual(start.call_count, 2)
            self.assertNotIn("--mechanics-check", start.call_args.args[1])
        panel.close()

    def test_failed_check_does_not_start(self):
        from qt_compat import QtCore
        panel = MechanicalPanel(["python", "ioc.py"], lambda: True)
        with patch.object(panel.process, "start") as start:
            panel.start_automatically()
            panel.finished(1, QtCore.QProcess.NormalExit)
            self.app.processEvents()
            self.assertEqual(start.call_count, 1)
            self.assertFalse(panel.active)
        panel.close()

    def test_stop_cancels_queued_start(self):
        from qt_compat import QtCore
        panel = MechanicalPanel(["python", "ioc.py"], lambda: True)
        with patch.object(panel.process, "start") as start:
            panel.start_automatically()
            panel.finished(0, QtCore.QProcess.NormalExit)
            panel.stop()
            self.app.processEvents()
            self.assertEqual(start.call_count, 1)
        panel.close()

    def test_split_ioc_readiness_marker(self):
        from engineering.ecmc_simulation_qt import SimulationConsole
        console = SimulationConsole(["fake"], ".", mechanical=["python", "ioc.py"])
        with patch.object(console.mechanical, "start_automatically") as start:
            console.append_process_output("All initialization ")
            start.assert_not_called()
            console.append_process_output("complete")
            start.assert_called_once()
            console.append_process_output("All initialization complete")
            start.assert_called_once()
        console.close()

    def test_online_tools_independent_of_plant_readiness(self):
        from engineering.ecmc_simulation_qt import SimulationConsole
        console = SimulationConsole(["fake"], ".", mechanical=["python", "ioc.py"])
        try:
            for active in (False, True, False):
                console.mechanical.active = active
                console.set_controls(True)
                self.assertTrue(console.online_button.isEnabled())
            console.stop_requested = True
            console.set_controls(True)
            self.assertFalse(console.online_button.isEnabled())
            console.stop_requested = False
            console.set_controls(False)
            self.assertFalse(console.online_button.isEnabled())
        finally:
            console.close()

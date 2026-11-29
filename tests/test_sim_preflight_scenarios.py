import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from engineering.ecmc_engineering_qt import QtWidgets
from engineering.ecmc_sim_preflight import coverage, preflight_rows
from engineering.ecmc_sim_scenarios import dump_scenario, load_scenario
from engineering.ecmc_virtual_tests_qt import VirtualTestsPanel
from engineering.ecmc_simulation_qt import SimulationOptionsDialog, simulation_command


class PhaseFourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_conservative_coverage(self):
        for hw, expected in [('EL7062_OPT', 'Functional'), ('EL7062', 'Functional'),
                             ('MO7062-0100_OPT', 'Functional'), ('EL7062_CST_OPT', 'Unsupported'),
                             ('EL7062_CST', 'Unsupported'),
                             ('EL7062_CSP', 'Functional'), ('EL7047_CSP', 'Unknown'),
                             ('EL7041', 'Functional'), ('EL1008', 'Manual'),
                             ('EL5101-0011', 'Manual'), ('${HW}', 'Unknown'),
                             ('EK1100', 'Passive'), ('CUSTOM', 'Unknown')]:
            with self.subTest(hw=hw):
                self.assertEqual(coverage(hw)[0], expected)

    def test_preflight_keeps_unresolved_and_duplicate_slave_ids(self):
        objects = [SimpleNamespace(kind='axis'),
                   SimpleNamespace(kind='slave', slave_id=2, details=[('HW_DESC', 'EL1008')]),
                   SimpleNamespace(kind='slave', slave_id=2, details=[('HW_DESC', '${HW}')])]
        rows = preflight_rows(objects)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][2], 'Unknown')

    def test_preflight_review_and_prebuilt_default(self):
        dialog = SimulationOptionsDialog(compatibility=[('2', 'CUSTOM', 'Unknown', 'Review')])
        self.assertFalse(dialog.local_sources.isChecked())
        buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
        self.assertFalse(buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled())
        dialog.review.setChecked(True)
        self.assertTrue(buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled())
        dialog.image.clear()
        self.assertFalse(buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled())
        dialog.close()

    def test_settings_are_validated_and_passed_without_shell_expansion(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            startup = Path(temp) / 'startup.cmd'
            startup.write_text('# fixture')
            settings = Path(temp) / 'model settings.json'
            settings.write_text('{"ec0.s2.ch01":{"mode":"csp"}}')
            command = simulation_command(startup, root, local_sources=False, settings=settings)
            self.assertNotIn('--local-sources', command)
            self.assertEqual(command[command.index('--sim-settings') + 1], str(settings.resolve()))
            with self.assertRaises(ValueError):
                simulation_command(startup, root, hardware_sim=False, settings=settings)
            for text in ('[]', '{"axis":{}}', '{"ec0.s2":[]}', '{"ec0.s2":{"x":NaN}}'):
                settings.write_text(text)
                with self.assertRaises(ValueError):
                    simulation_command(startup, root, settings=settings)

    def test_scenario_roundtrip_loading_never_runs_or_reuses_confirmation(self):
        panel = VirtualTestsPanel(Path('.'), lambda: False)
        panel.confirm.setChecked(True)
        data = panel.scenario()
        data.update(suites=['motion', 'slit'], motion_cases=['plc'], slit_cases=['homing'], slit_loop='open')
        with patch.object(panel.process, 'start') as start:
            panel.apply_scenario(load_scenario(dump_scenario(data)))
            start.assert_not_called()
            self.assertFalse(panel.confirm.isChecked())
            self.assertEqual(panel.scenario(), data)
            panel.start()
            start.assert_not_called()
            panel.confirm.setChecked(True)
            panel.start()
            args = start.call_args.args[1]
            self.assertIn('--prebuilt', args)
            self.assertIn('homing', args)
        panel.close()

    def test_invalid_scenarios_do_not_mutate_controls(self):
        panel = VirtualTestsPanel(Path('.'), lambda: False)
        original = panel.scenario()
        for changes in ({'version': True}, {'suites': ['live']}, {'slit_loop': 'unknown'},
                        {'motion_cases': ['plc', 'plc']}, {'image': ''}, {'command': 'execute'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                panel.apply_scenario(dict(original, **changes))
            self.assertEqual(panel.scenario(), original)
        with self.assertRaises(ValueError):
            load_scenario('{"version":1,"version":1}')
        panel.close()

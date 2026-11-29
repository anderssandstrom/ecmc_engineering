"""No IOC/network: verify operator gating and bounded helper lifecycle."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from engineering.ecmc_engineering_qt import QtCore, QtWidgets
from engineering.ecmc_sim_fault_qt import FaultInjectionPanel
from engineering.ecmc_simulation_qt import SimulationConsole, simulation_online_environment


class FaultPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.active = True
        self.panel = FaultInjectionPanel('SIMTEST', lambda: self.active)
        self.addCleanup(self.panel.close)

    def wait_until(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(predicate())

    def test_requires_running_simulation_and_fresh_confirmation(self):
        p = self.panel
        with patch.object(p.process, 'start') as start:
            p.start()
            start.assert_not_called()
            p.confirm.setChecked(True)
            p.value.setText('0xff')
            self.assertFalse(p.confirm.isChecked())
            p.confirm.setChecked(True)
            self.active = False
            p.start()
            start.assert_not_called()
            p.refresh_controls()
            self.assertFalse(p.confirm.isChecked())
            self.active = True
            p.confirm.setChecked(True)
            p.start()
            args = start.call_args.args[1]
            self.assertEqual(args[2:], ['SIMTEST', '0', '0', 'binaryInput01', '255'])
            self.assertFalse(p.confirm.isChecked())
            p.start()
            start.assert_called_once()

    def test_invalid_input_does_not_start(self):
        for value in ('1.2', 'nan', '1; command', ''):
            self.panel.value.setText(value)
            self.panel.confirm.setChecked(True)
            with patch.object(self.panel.process, 'start') as start:
                self.panel.start()
                start.assert_not_called()

    def run_fake(self, script):
        p = self.panel
        real_start = p.process.start
        p.confirm.setChecked(True)
        with patch.object(p.process, 'start', side_effect=lambda *_: real_start(sys.executable, ['-u', '-c', script])):
            p.start()

    def test_success_and_nonzero_exit(self):
        for script, status in (("print('Immediate readback: 0')", 'completed'),
                               ("raise SystemExit(2)", 'failed')):
            self.run_fake(script)
            self.wait_until(lambda: not self.panel.is_running())
            self.assertIn(status, self.panel.status.text())
            self.assertFalse(self.panel.timeout.isActive())
            self.assertFalse(self.panel.confirm.isChecked())
        self.assertIn('Immediate readback: 0', self.panel.output.toPlainText())

    def test_timeout_and_cancel_do_not_retry_or_claim_rollback(self):
        self.run_fake('import time; time.sleep(30)')
        self.panel.timeout.start(20)
        self.wait_until(lambda: not self.panel.is_running())
        self.assertIn('Timed out; write may have occurred', self.panel.status.text())
        self.run_fake('import time; time.sleep(30)')
        self.panel.cancel()
        self.assertFalse(self.panel.is_running())
        self.assertIn('Cancelled; write may have occurred', self.panel.status.text())

    def test_failed_to_start_is_visible(self):
        p = self.panel
        real_start = p.process.start
        p.confirm.setChecked(True)
        with patch.object(p.process, 'start', side_effect=lambda *_: real_start('/missing/fault-helper', [])):
            p.start()
        self.wait_until(lambda: 'Could not start' in p.status.text())
        self.assertFalse(p.timeout.isActive())

    def test_local_environment_clears_name_servers(self):
        with patch.dict(os.environ, {'EPICS_CA_NAME_SERVERS': 'live-host',
                                     'EPICS_CA_ADDR_LIST': 'live-host'}):
            env = simulation_online_environment()
            self.assertFalse(env.contains('EPICS_CA_NAME_SERVERS'))
            self.assertEqual(env.value('EPICS_CA_ADDR_LIST'), '127.0.0.1')
            self.assertEqual(os.environ['EPICS_CA_NAME_SERVERS'], 'live-host')

    def test_console_stop_and_exit_cancel_helper(self):
        with tempfile.TemporaryDirectory() as root:
            console = SimulationConsole([sys.executable, '-u', '-c', 'input()'], root)
            self.addCleanup(console.close)
            console.start()
            self.wait_until(lambda: console.process.state() == QtCore.QProcess.Running)
            panel = console.fault_injection
            panel.process.start(sys.executable, ['-c', 'import time; time.sleep(30)'])
            console.request_stop()
            self.assertFalse(panel.is_running())
            self.assertFalse(panel.start_button.isEnabled())
            self.wait_until(lambda: not console.is_running())
            # Unexpected launcher exit uses the same cancellation path.
            panel.process.start(sys.executable, ['-c', 'import time; time.sleep(30)'])
            console.finished(1, QtCore.QProcess.NormalExit)
            self.assertFalse(panel.is_running())

    def test_no_prefix_has_no_injection_controls(self):
        console = SimulationConsole(['unused'], '.', stop_with_interrupt=True, ioc_name=None)
        self.assertIsNone(console.fault_injection)
        console.close()
